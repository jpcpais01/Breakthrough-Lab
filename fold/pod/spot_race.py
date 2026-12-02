"""The counters with their spotters on the race clock: counting on the card, then the spotter's kind
part on the card too (spot_card.py), its word part on the pod's cores at the same time.

    FOLD_STREAM=pod FOLD_POD_WORDS=100000000 python pod/spot_race.py 100000000 400,200,300 4 a40r
        words to count | kinds of the counters | the spotter learns from every 4th word | a name for the files

    SPOT_PARTS   3 = kind part and word part (default), 2 = kind part only
    SPOT_BATCH   words per batch on the card (default 8192)
    SPOT_HIDDEN  hidden units next to the rows (default 0 = the rows alone); SPOT_ROWS=0 drops the rows' own weights
    SPOT_PASSES  passes of the kind part (default 1; each takes the next words); SPOT_WPASSES, SPOT_WSTEP for the word part
    SPOT_WARM    words of an untimed first go that compiles everything (default 2000000; 0 = none)

The clock (RACE.md): from putting the text on the card to the end of the last pass, counters one
after another; it stops while a counter is scored. The first go is not timed, as in the race.
Prints per counter and for the counters together the open half and the held-out bits per word,
without and with the spotter, and the seconds of each stage. Results: runs/spot_race_<name>.json.
"""
import os, sys, time, json, pickle, threading
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pod"))
import torch                                        # noqa: E402
import data as D, fast as FA, kinds_fast as KF, spot as S, spot_card as SC       # noqa: E402
import spot_pod as P                                # noqa: E402

LR = float(os.environ.get("SPOT_LR", "0.05"))
A0 = float(os.environ.get("SPOT_A0", "1.0"))
PARTS = int(os.environ.get("SPOT_PARTS", "3"))
BATCH = int(os.environ.get("SPOT_BATCH", "8192"))
HIDDEN = int(os.environ.get("SPOT_HIDDEN", "0"))
HLR = float(os.environ.get("SPOT_HLR", "0.002"))
PASSES = int(os.environ.get("SPOT_PASSES", "1"))       # passes of the kind part on the card
WPASSES = int(os.environ.get("SPOT_WPASSES", "1"))     # passes of the word part on the cores
WSTEP = int(os.environ.get("SPOT_WSTEP", "1"))         # the word part learns from every (step x WSTEP)th word
ROWS = int(os.environ.get("SPOT_ROWS", "1"))           # with a hidden layer: keep the rows' own weights next to it
WARM = int(os.environ.get("SPOT_WARM", "2000000"))


def go(train, held, starts, words, Cs, step, tag, half, say, score=True):
    n = len(train)
    dev = FA.device()
    threads = FA.use_cores()
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    wid = {w: i for i, w in enumerate(words)}
    is_end_w = np.zeros(len(words), dtype=bool)
    for p in (".", "?", "!"):
        is_end_w[wid[p]] = True
    t0 = time.time()
    sym = torch.from_numpy(train.astype(np.int32)).to(dev)
    counts = np.bincount(train, minlength=len(words))
    w = FA.Words(sym)
    co = KF.Company(sym, counts, words, seed=int(os.environ.get("FAST_SEED", "0")))
    sent = torch.from_numpy(S.sentence_starts(train, is_end_w, starts)).to(dev)
    places = torch.arange(1, n, step, device=dev)
    sync()
    t_shared = time.time() - t0
    say("exact words counted and neighbours gathered: %.1f s" % t_shared)
    W = w.table() if (PARTS & 1 or score) else None
    t_table = time.time() - t0 - t_shared
    res = {"tag": tag, "words": n, "counters": Cs, "step": step, "cores": threads, "device": str(dev), "lr": LR, "a0": A0,
           "parts": PARTS, "batch": BATCH, "hidden": HIDDEN, "passes": PASSES, "word_passes": WPASSES, "word_step": WSTEP, "rows": ROWS, "hidden_lr": HLR,
           "seconds_shared": t_shared, "seconds_word_table_to_host": t_table, "per": {}}
    base_e, mine_e, base_h, mine_h = [], [], [], []
    for C in Cs:
        t1 = time.time()
        kind, end, _ = co.learn(C, threads, log=lambda *a: None)
        tk = torch.from_numpy(kind.astype(np.int32)).to(dev)
        is_end = FA.ends(kind, words, int(kind.max()) + 1)
        is_end_t = torch.from_numpy(is_end).to(dev)
        CC = int(kind.max()) + 1
        g = w.sums(tk) if (PARTS & 1 or score) else None
        ks = tk[sym.long()]
        K = FA.Kinds(ks, is_end_t, 2 * CC)
        sync()
        t_count = time.time() - t1
        m = sp = None
        t_host = 0.0
        word_stats = [None]

        def host():                                 # the counter as the host scores it (and the word part learns from it)
            gt, Kt = g.table(), K.table()
            mm = FA.counter(words, counts, kind, W, gt, Kt, is_end, end)
            return mm, S.Spotter(mm, a0=A0, parts=1)

        th = None
        if PARTS & 1:                               # the word part needs the tables on the host: on the clock
            t2 = time.time()
            m, sp = host()
            t_host = time.time() - t2

            def word_part():
                for _ in range(WPASSES):
                    word_stats[0] = sp.learn(train, starts, lr=LR, klr=LR, step=step * WSTEP, threads=threads)
            th = threading.Thread(target=word_part)
        t3 = time.time()
        if th is not None:
            th.start()
        lay = SC.Lay(K, ks, is_end_t, CC)
        sync()
        t_lay = time.time() - t3
        Wk = Ak = None
        net = None
        for ps in range(PASSES):                    # each pass takes the next words: with every 4th word, four passes read all of them once
            pl = places + (ps % step)
            pl = pl[pl < n]
            if HIDDEN:
                net, st = SC.learn_deep(lay, sym, sent, pl, hidden=HIDDEN, lr=LR, lr2=HLR, a0=A0, batch=BATCH, net=net, linear=bool(ROWS))
            else:
                Wk, Ak, st = SC.learn(lay, sym, sent, pl, lr=LR, a0=A0, batch=BATCH, W=Wk, A=Ak, warm=256 if ps == 0 else BATCH)
        sync()
        t_card = time.time() - t3
        if th is not None:
            th.join()
        t_spot = time.time() - t3
        del lay, Ak
        if not score:
            del K, g, tk, ks, Wk, net
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue
        t4 = time.time()
        if m is None:
            m, sp = host()
        t_host_after = time.time() - t4
        del g, K, tk, ks
        if HIDDEN:
            deep = net.to_host()
            del net
        else:
            sp.Wk = Wk.cpu().numpy()
            del Wk
        sp.parts = 3 if PARTS & 1 else 2
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        say("%d kinds: sorted and counted in %.1f s | tables to the host %.1f s (%s) | laid out %.1f s, kind part on the card %.1f s over %d words, with the word part %.1f s | kind %.4f to %.4f bits%s" % (
            CC, t_count, t_host if PARTS & 1 else t_host_after, "on the clock" if PARTS & 1 else "for scoring only", t_lay, t_card - t_lay, st[0], t_spot, st[1], st[2],
            (", word inside its kind %.4f to %.4f" % (word_stats[0][1], word_stats[0][2])) if word_stats[0] else ""))
        t5 = time.time()
        if HIDDEN:
            sp.kinds = lambda s_, sent_: SC.kinds_deep(deep, sp, s_, sent_)
        hs = FA.held_spans(len(held))
        hb = FA.score_all(m, held, hs)[1:]
        hm = sp.held_logs(held)
        names, sizes, eb, em = SC.exam_logs(sp, half)         # as P.exam_logs, the kind part for many sentences at once
        base_e.append(eb); mine_e.append(em); base_h.append(hb); mine_h.append(hm)
        r0, r1 = P.right([eb], names, sizes), P.right([em], names, sizes)
        t0g, t1g = P.right(base_e, names, sizes), P.right(mine_e, names, sizes)
        say("   alone: open half %.2f, with the spotter %.2f | held-out %.4f, with the spotter %.4f bits per word | scored in %.0f s" % (
            100 * r0["MEAN"], 100 * r1["MEAN"], -hb.mean(), -hm.mean(), time.time() - t5))
        say("   counters so far together: open half %.2f, with the spotter %.2f | held-out %.4f, %.4f" % (
            100 * t0g["MEAN"], 100 * t1g["MEAN"], -P.mixed(base_h).mean(), -P.mixed(mine_h).mean()))
        res["per"][str(C)] = {"kinds": CC, "seconds_count": t_count, "seconds_tables_to_host": t_host if PARTS & 1 else t_host_after,
                              "tables_on_the_clock": bool(PARTS & 1), "seconds_layout": t_lay, "seconds_card": t_card, "seconds_spotter": t_spot,
                              "words_learned_from": int(st[0]), "kind_bits": [st[1], st[2]],
                              "alone": [100 * r0["MEAN"], 100 * r1["MEAN"]], "together": [100 * t0g["MEAN"], 100 * t1g["MEAN"]],
                              "held_alone": [float(-hb.mean()), float(-hm.mean())],
                              "held_together": [float(-P.mixed(base_h).mean()), float(-P.mixed(mine_h).mean())],
                              "families_together": {f: [100 * t0g[f], 100 * t1g[f]] for f in names}}
        clock = t_shared + (t_table if PARTS & 1 else 0.0) + sum(v["seconds_count"] + v["seconds_spotter"] + (v["seconds_tables_to_host"] if PARTS & 1 else 0.0)
                                                                 for v in res["per"].values())
        res["per"][str(C)]["clock_so_far"] = clock
        say("   on the race clock so far: %.1f s (%.2f minutes)" % (clock, clock / 60))
        pickle.dump({"names": names, "sizes": sizes, "exam_base": eb, "exam_spot": em, "held_base": hb, "held_spot": hm},
                    open(os.path.join(HERE, "runs", "spot_race_%s_%d.pkl" % (tag, C)), "wb"))
        json.dump(res, open(os.path.join(HERE, "runs", "spot_race_%s.json" % tag), "w"), indent=1)
        del sp, m
    if score:
        last = res["per"][str(Cs[-1])]
        say("ALL: %d counters together, open half %.2f without and %.2f with the spotter | %.2f minutes on the race clock" % (
            len(Cs), last["together"][0], last["together"][1], last["clock_so_far"] / 60))
        res["minutes"] = last["clock_so_far"] / 60
        json.dump(res, open(os.path.join(HERE, "runs", "spot_race_%s.json" % tag), "w"), indent=1)
    del w, co, sym, sent, places
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def main():
    words_n = int(sys.argv[1])
    Cs = [int(x) for x in sys.argv[2].split(",")]
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    tag = sys.argv[4] if len(sys.argv) > 4 else "run"
    half = sys.argv[5] if len(sys.argv) > 5 else "dev"
    say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)      # noqa: E731
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts, words_n)
    dev = FA.device()
    say("%d words, counters with %s kinds, spotter on every %s word (parts %d, batches of %d, %d hidden units), on %s and %d cores" % (
        len(train), Cs, "" if step == 1 else "%dth" % step, PARTS, BATCH, HIDDEN,
        torch.cuda.get_device_name(0) if dev.type == "cuda" else "the processor", FA.use_cores()))
    if WARM and WARM < len(train):
        t0 = time.time()
        go(train[:WARM], held[:2000], starts[starts < WARM], words, [100], step, tag + "_warm", half, lambda *a: None, score=False)
        say("first go on %d words, not timed (compiling): %.0f s" % (WARM, time.time() - t0))
    go(train, held, starts, words, Cs, step, tag, half, say)


if __name__ == "__main__":
    main()
