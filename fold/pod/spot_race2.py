"""The counters with their spotters on the race clock, both parts of the spotter learned on the card.

Per counter: counting on the card; its tables to the host; then the pod's cores look up the counter's
shares for the word part (spot.word_base), a million words at a time, and the card learns the kind part
and the word part from them as they come (spot_card.learn_both), with or without a hidden layer.

    FOLD_STREAM=pod FOLD_POD_WORDS=100000000 python pod/spot_race2.py 100000000 400,200 4 a40j
        words to count | kinds of the counters | the spotter learns from every 4th word | a name for the files

    SPOT_PARTS   3 = kind part and word part (default), 1 = word part only
    SPOT_T       top words per kind that the word part re-weighs (default 16)
    SPOT_HIDDEN  hidden units shared by both parts (default 0 = the rows alone); SPOT_WHIDDEN=0 keeps them from the word part
    SPOT_PASSES  passes (default 1; each takes the next words, so with every 4th word four passes read all of them once)
    SPOT_BATCH   words per batch on the card (default 16384)
    SPOT_WARM    words of an untimed first go that compiles everything (default 2000000; 0 = none)
    SPOT_HEAPS   count the exact words in this many heaps, each sorted by itself (default 1): for texts over 100M words
    SPOT_FORGET  1 = leave out runs of 3 to 5 words that were seen once (tables about six times smaller)
    SPOT_SORT_FROM  sort the words into kinds by their neighbours in the first so many words (default: all)
    SPOT_SEE     which rows the spotter has (default 15; +64 adds the kind just before paired with the kind 2 to 8 places back)
    SPOT_MAXW    the kind part gives rows to the so many most frequent words as words seen before (default 30000)
    SPOT_READ    the spotter learns from the stream up to this word (default: the counted words). More than the
                 counted words = it also reads text the counter did not count (nothing is left out of the counts
                 there; the held-out end of the stream is never read). SPOT_READ_FROM: and from this word on (default 0)
    SPOT_KINDS   a name: the sorting into kinds is saved under it (runs/kinds_<name>_<words sorted from>_<kinds>.pkl) and used again by
                 later runs with the same name, so that two settings of the spotter are compared on the same counters;
                 the sorting's seconds, as measured when it was made, stay on the clock
    SPOT_LR      step of the rows' weights (default 0.05); SPOT_WLR a step of its own for the word part
    SPOT_SEQ     hidden units of a recurrent layer (a GRU over the sentence so far) in place of SPOT_HIDDEN's bag
                 (default 0 = none; the spotter must read every word: step 1). SPOT_SEQ_W: width of what it hands
                 the word part (default 64; 0 = kind part only), SPOT_SEQ_EMB (128), SPOT_SEQ_LAYERS (1), SPOT_SEQ_LMAX (64)
    SPOT_LAZY    1 (default) = the card keeps nothing per word read, so the spotter can read a text of any length;
                 0 = the layout of the runs up to step 5 (same guesses, arrays as long as the text read)

The clock (RACE.md): from putting the text on the card to the end of the last pass, counters one after
another; it stops while a counter is scored. Results: runs/spot_race2_<name>.json and a .pkl per counter.
"""
import os, sys, time, json, pickle, threading, queue, resource
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pod"))
import torch                                        # noqa: E402
import data as D, fast as FA, kinds_fast as KF, spot as S, spot_card as SC       # noqa: E402
import spot_pod as P                                # noqa: E402

LR = float(os.environ.get("SPOT_LR", "0.05"))
A0 = float(os.environ.get("SPOT_A0", "1.0"))
WLR = float(os.environ.get("SPOT_WLR", "0")) or None      # a step of its own for the word part (default: SPOT_LR)
PARTS = int(os.environ.get("SPOT_PARTS", "3"))
T = int(os.environ.get("SPOT_T", "16"))
BATCH = int(os.environ.get("SPOT_BATCH", "16384"))
HIDDEN = int(os.environ.get("SPOT_HIDDEN", "0"))
WHIDDEN = int(os.environ.get("SPOT_WHIDDEN", "1"))
HLR = float(os.environ.get("SPOT_HLR", "0.002"))
PASSES = int(os.environ.get("SPOT_PASSES", "1"))
WARM = int(os.environ.get("SPOT_WARM", "2000000"))
CHUNK = int(os.environ.get("SPOT_CHUNK", "1000000"))
HEAPS = int(os.environ.get("SPOT_HEAPS", "1"))          # the exact words are counted in this many heaps (fast.Words.big): for texts over 100M words
FORGET = (3, 4, 5) if os.environ.get("SPOT_FORGET", "0") == "1" else ()     # leave out runs of 3 to 5 words that were seen once
PIECE = int(os.environ.get("SPOT_PIECE", "100000000"))  # sightings sorted at a time when the kinds are counted, places looked at at a time
SORT_FROM = int(os.environ.get("SPOT_SORT_FROM", "0"))  # the words are sorted into kinds by their neighbours in the first so many words (0 = all)
READ = int(os.environ.get("SPOT_READ", "0"))            # the spotter reads the stream up to this word (0 = the counted words; more = text that was not counted)
READ_FROM = int(os.environ.get("SPOT_READ_FROM", "0"))  # ... and from this word on
SEE = int(os.environ.get("SPOT_SEE", "15"))             # which rows the spotter has (spot_card.rows): 15 = as always; +64 = the kind just before paired with the kind d places back
DBACK = int(os.environ.get("SPOT_D", "8"))              # places back that get rows of their own
MAXW = int(os.environ.get("SPOT_MAXW", "30000"))        # the kind part: only the so many most frequent words get rows of their own as words seen before
SEQ = int(os.environ.get("SPOT_SEQ", "0"))              # hidden units of a recurrent layer over the sentence so far (spot_card.SeqNet), in place of the bag; 0 = none
SEQ_W = int(os.environ.get("SPOT_SEQ_W", "64"))         # ... the width of what it hands the word part (0 = it feeds the kind part only)
SEQ_EMB = int(os.environ.get("SPOT_SEQ_EMB", "128"))
SEQ_LAYERS = int(os.environ.get("SPOT_SEQ_LAYERS", "1"))
SEQ_LMAX = int(os.environ.get("SPOT_SEQ_LMAX", "64"))   # a sentence longer than this is read in pieces
KINDS = os.environ.get("SPOT_KINDS", "")      # a name: the sorting into kinds is kept under it and used again by later runs
LAZY = os.environ.get("SPOT_LAZY", "1") == "1"  # the card keeps nothing per word read (spot_card.Lay2); 0 = the layout of the first runs
PEAK = {}                                     # run name -> the most the card held in each stage, GB


def go(text, n, held, starts, words, Cs, step, tag, half, say, score=True):
    """text: the stream from its first word; its first n words are counted, the spotter may read on."""
    text = np.asarray(text, dtype=np.int32)
    train = text[:n]
    dev = FA.device()
    threads = FA.use_cores()
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    peak = PEAK[tag] = {}

    def mark(stage):                                # the most the card held during a stage, in GB
        if dev.type == "cuda":
            peak[stage] = round(max(peak.get(stage, 0.0), torch.cuda.max_memory_allocated() / 2 ** 30), 2)
            torch.cuda.reset_peak_memory_stats()
    wid = {w: i for i, w in enumerate(words)}
    is_end_w = np.zeros(len(words), dtype=bool)
    for p in (".", "?", "!"):
        is_end_w[wid[p]] = True
    ns = min(len(text), READ) if READ else n        # the spotter reads the words r0..ns of the stream; those from n on were not counted
    r0 = READ_FROM if READ_FROM < ns else 0
    assert LAZY or ns <= n, "reading text that was not counted needs SPOT_LAZY=1"
    assert not SEQ or (step == 1 and PARTS == 3), "the recurrent layer reads every word, for both parts"
    nc = min(n, SORT_FROM) if SORT_FROM else n      # the sorting into kinds looks at the neighbours in the first nc words
    t0 = time.time()
    sym_all = torch.from_numpy(text).to(dev)
    sym = sym_all[:n]
    counts = np.bincount(train, minlength=len(words))
    w = FA.Words(sym, parts=HEAPS, forget=FORGET, piece=PIECE)
    sync()
    t_words = time.time() - t0
    mark("exact words counted")
    co = KF.Company(sym[:nc], counts if nc == n else np.bincount(train[:nc], minlength=len(words)), words, seed=int(os.environ.get("FAST_SEED", "0")))
    sent = S.sentence_starts(text[:ns], is_end_w, starts[starts < ns])
    sent = SC.Starts(sent, dev) if LAZY else torch.from_numpy(sent).to(dev)
    sym_s = sym_all if LAZY else sym[:ns].long()
    sync()
    t_shared = time.time() - t0
    mark("neighbours gathered")
    say("exact words counted (%.1f s, %d entries%s) and neighbours gathered: %.1f s" % (
        t_words, w.keys, ", %d heaps, runs of 3 to 5 words seen once left out" % HEAPS if FORGET else "", t_shared))
    W = w.table()
    w.lv = None                                     # the sums over a kind need only the runs' own list (w.levels)
    t_table = time.time() - t0 - t_shared
    mark("word table to the host")
    res = {"tag": tag, "words": n, "counters": Cs, "step": step, "cores": threads, "device": str(dev), "lr": LR, "word_lr": WLR, "a0": A0,
           "kinds_kept_as": KINDS, "parts": PARTS, "T": T, "batch": BATCH, "hidden": HIDDEN, "word_hidden": WHIDDEN, "hidden_lr": HLR, "passes": PASSES,
           "heaps": HEAPS, "forget": list(FORGET), "sorted_from_words": nc, "spotter_reads_from": r0, "spotter_reads_words": ns, "lazy": LAZY, "recurrent": [SEQ, SEQ_W, SEQ_EMB, SEQ_LAYERS, SEQ_LMAX], "see": SEE, "places_back": DBACK, "words_with_rows": MAXW, "word_entries": int(w.keys),
           "seconds_words": t_words, "seconds_shared": t_shared, "seconds_word_table_to_host": t_table, "per": {}}
    base_e, mine_e, base_h, mine_h = [], [], [], []
    for C in Cs:
        t1 = time.time()
        kf = os.path.join(HERE, "runs", "kinds_%s_%d_%d.pkl" % (KINDS, nc, C)) if (KINDS and score) else None      # by the words it was sorted from
        if kf and os.path.exists(kf):               # the same sorting as an earlier run: its seconds go on the clock as measured then
            kind, end, t_sort = pickle.load(open(kf, "rb"))
        else:
            kind, end, _ = co.learn(C, threads, log=lambda *a: None)
            sync()
            t_sort = time.time() - t1
            if kf:
                pickle.dump((kind, end, t_sort), open(kf, "wb"))
        mark("sorted into kinds")
        t1 = time.time()
        tk = torch.from_numpy(kind.astype(np.int32)).to(dev)
        CC = int(kind.max()) + 1
        is_end = FA.ends(kind, words, CC)
        is_end_t = torch.from_numpy(is_end).to(dev)
        g = w.sums(tk)
        ks = torch.cat([tk[sym[a:a + PIECE].long()] for a in range(0, n, PIECE)])
        K = FA.Kinds(ks, is_end_t, 2 * CC, piece=PIECE if n > PIECE else 0)
        sync()
        t_count = t_sort + time.time() - t1
        mark("kinds counted")
        t2 = time.time()
        gt = g.table()
        del g
        m = FA.counter(words, counts, kind, W, gt, K.table(), is_end, end)
        del gt
        sp = S.Spotter(m, T=T, a0=A0, parts=3, bits=8, kbits=8)          # its own weight tables are not used: the weights live on the card
        sp.see = sp.ksee = SEE
        sp.D = DBACK
        sp.maxw = MAXW
        ks_np = m.kind[text[:ns]].astype(np.int32)
        ks_read = ks if ns <= n else torch.cat([ks, tk[sym_all[n:ns].long()]])
        t_host = time.time() - t2
        mark("tables to the host")
        t3 = time.time()
        q = queue.Queue(maxsize=8)

        def feeder():                               # the counter's shares for the word part, a chunk of words at a time, on the cores
            try:
                for ps in range(PASSES):
                    lo = r0 + 1 + (ps % step)
                    segs = [(lo, min(ns, n), True)] if lo < n else []       # counted text: each sighting left out of the counts as it is read
                    if ns > n:                                              # text that was not counted: nothing to leave out
                        segs.append((lo if lo >= n else lo + -(-(n - lo) // step) * step, ns, False))
                    for s0, s1, loo in segs:
                        total = len(range(s0, s1, step))
                        if total <= 0:
                            continue
                        cuts = np.linspace(0, total, max(1, total // CHUNK) + 1).astype(np.int64)
                        for c in range(len(cuts) - 1):
                            a, b = s0 + int(cuts[c]) * step, min(s0 + int(cuts[c + 1]) * step, s1)
                            q.put((a, b, loo, sp.word_bases(text[:ns], a, b, step, loo, threads=max(1, threads - 1), ks=ks_np)))
            except BaseException as e:           # a feeder that dies must not leave the card waiting for ever
                q.put(e)
                return
            q.put(None)

        th = threading.Thread(target=feeder)
        th.start()
        lay = SC.Lay2(K, is_end_t, CC).read(ks_read) if LAZY else SC.Lay(K, ks[:ns], is_end_t, CC)
        del K
        slot_t = torch.from_numpy(sp.slot.astype(np.int64)).to(dev)
        sync()
        t_lay = time.time() - t3
        mark("laid out")
        net = wh = None
        tot = np.zeros(5)
        waited = 0.0
        while True:
            tw = time.time()
            item = q.get()
            waited += time.time() - tw
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            a, b, loo, bases = item
            if SEQ:
                net, wh, st = SC.learn_seq(lay, sym_s, sent, a, b, bases, slot_t, net=net, wh=wh, hidden=SEQ, T=T, lr=LR, lr2=HLR, a0=A0, batch=BATCH,
                                           lr_w=WLR, loo=loo, see=SEE, D=DBACK, maxw=MAXW, emb=SEQ_EMB, layers=SEQ_LAYERS, wproj=SEQ_W, lmax=SEQ_LMAX)
                tot += np.array([st[0], st[0] * st[1], st[0] * st[2], st[0] * st[3], st[0] * st[4]])
                continue
            places = torch.arange(a, b, step, device=dev)
            net, wh, st = SC.learn_both(lay, sym_s, sent, places, bases, slot_t, net=net, wh=wh, hidden=HIDDEN, T=T, lr=LR, lr2=HLR, a0=A0,
                                        batch=BATCH, kind_part=bool(PARTS & 2), word_hidden=bool(WHIDDEN), lr_w=WLR, loo=loo, see=SEE, D=DBACK, maxw=MAXW)
            tot += np.array([st[0], st[0] * st[1], st[0] * st[2], st[0] * st[3], st[0] * st[4]])
        th.join()
        sync()
        t_spot = time.time() - t3
        mark("spotter learned")
        del lay, ks, ks_read, tk
        if not score:
            del net, wh
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue
        net_h = net.to_host() if net is not None else None
        wh_h = wh.to_host()
        del net, wh
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        nw = tot[0]
        say("%d kinds: sorted and counted in %.1f s | tables to the host %.1f s | laid out %.1f s, both parts learned from %d words in %.1f s (the card waited %.1f s for the cores) | kind %.4f to %.4f bits, word inside its kind %.4f to %.4f" % (
            CC, t_count, t_host, t_lay, nw, t_spot, waited, tot[1] / nw, tot[2] / nw, tot[3] / nw, tot[4] / nw))
        t5 = time.time()

        def kinds_fn(s_, sent_):
            if SEQ:
                return SC.kinds_seq(net_h, sp, s_, sent_)
            if PARTS & 2:
                return SC.kinds_deep(net_h, sp, s_, sent_)
            parts = np.empty((len(s_) - 1, 2))
            m.score_ids(np.asarray(s_, dtype=np.int32), parts)
            return parts[:, 0]

        def within_fn(s_, sent_, bases=None):
            if SEQ:
                return SC.within_seq(net_h, wh_h, sp, s_, sent_, bases)
            return SC.within_deep(net_h, wh_h, sp, s_, sent_, bases)

        sp.kinds = kinds_fn
        sp.within = within_fn
        hs = FA.held_spans(len(held))
        hb = FA.score_all(m, held, hs)[1:]
        hm = sp.held_logs(held)
        names, sizes, eb, em = SC.exam_logs(sp, half, kinds_fn, within_fn=within_fn)
        base_e.append(eb); mine_e.append(em); base_h.append(hb); mine_h.append(hm)
        x0, x1 = P.right([eb], names, sizes), P.right([em], names, sizes)      # not r0: that is where the spotter starts reading, and the next counter needs it
        t0g, t1g = P.right(base_e, names, sizes), P.right(mine_e, names, sizes)
        say("   alone: open half %.2f, with the spotter %.2f | held-out %.4f, with the spotter %.4f bits per word | scored in %.0f s" % (
            100 * x0["MEAN"], 100 * x1["MEAN"], -hb.mean(), -hm.mean(), time.time() - t5))
        say("   counters so far together: open half %.2f, with the spotter %.2f | held-out %.4f, %.4f" % (
            100 * t0g["MEAN"], 100 * t1g["MEAN"], -P.mixed(base_h).mean(), -P.mixed(mine_h).mean()))
        res["per"][str(C)] = {"kinds": CC, "seconds_count": t_count, "seconds_tables_to_host": t_host, "seconds_layout": t_lay, "seconds_spotter": t_spot,
                              "seconds_card_waited": waited, "words_learned_from": int(nw), "kind_bits": [tot[1] / nw, tot[2] / nw], "word_bits": [tot[3] / nw, tot[4] / nw],
                              "alone": [100 * x0["MEAN"], 100 * x1["MEAN"]], "together": [100 * t0g["MEAN"], 100 * t1g["MEAN"]],
                              "held_alone": [float(-hb.mean()), float(-hm.mean())],
                              "held_together": [float(-P.mixed(base_h).mean()), float(-P.mixed(mine_h).mean())],
                              "families_together": {f: [100 * t0g[f], 100 * t1g[f]] for f in names}}
        clock = t_shared + t_table + sum(v["seconds_count"] + v["seconds_tables_to_host"] + v["seconds_spotter"] for v in res["per"].values())
        res["per"][str(C)]["clock_so_far"] = clock
        say("   on the race clock so far: %.1f s (%.2f minutes)" % (clock, clock / 60))
        pickle.dump({"names": names, "sizes": sizes, "exam_base": eb, "exam_spot": em, "held_base": hb, "held_spot": hm},
                    open(os.path.join(HERE, "runs", "spot_race2_%s_%d.pkl" % (tag, C)), "wb"))
        json.dump(res, open(os.path.join(HERE, "runs", "spot_race2_%s.json" % tag), "w"), indent=1)
        del sp, m, net_h, wh_h
    if score:
        last = res["per"][str(Cs[-1])]
        say("ALL: %d counters together, open half %.2f without and %.2f with the spotter | %.2f minutes on the race clock" % (
            len(Cs), last["together"][0], last["together"][1], last["clock_so_far"] / 60))
        res["minutes"] = last["clock_so_far"] / 60
        res["card_gb_by_stage"] = peak
        res["host_peak_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)
        if peak:
            say("the most the card held, GB: " + ", ".join("%s %.1f" % kv for kv in peak.items()) + " | host %.1f" % res["host_peak_gb"])
        json.dump(res, open(os.path.join(HERE, "runs", "spot_race2_%s.json" % tag), "w"), indent=1)
    del w, co, sym, sym_all, sym_s, sent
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
    n = len(train)
    end = max(n, min(READ, len(fsym) - len(held))) if READ else n      # the held-out end of the stream is never read
    text = fsym[:end]
    dev = FA.device()
    say("%d words, counters with %s kinds, spotter on every %s word (parts %d, %d top words, batches of %d, %d hidden units%s, %d pass%s), on %s and %d cores" % (
        len(train), Cs, "" if step == 1 else "%dth" % step, PARTS, T, BATCH, HIDDEN, "" if WHIDDEN or not HIDDEN else " for the kind part only",
        PASSES, "" if PASSES == 1 else "es", torch.cuda.get_device_name(0) if dev.type == "cuda" else "the processor", FA.use_cores()))
    if WARM and WARM < len(train):
        t0 = time.time()
        go(text[:WARM], WARM, held[:2000], starts[starts < WARM], words, [100], step, tag + "_warm", half, lambda *a: None, score=False)
        say("first go on %d words, not timed (compiling): %.0f s" % (WARM, time.time() - t0))
    try:
        if end > n or READ_FROM:
            say("the spotter reads the words %d to %d of the stream; from %d on they were not counted" % (READ_FROM, end if READ else n, n))
        go(text, n, held, starts, words, Cs, step, tag, half, say)
    except BaseException:
        if PEAK.get(tag):                           # a run that did not fit says how far it got
            say("stopped; the most the card held before that, GB: " + ", ".join("%s %.1f" % kv for kv in PEAK[tag].items()))
        raise


if __name__ == "__main__":
    main()
