"""Counters made on the card (fast.py), each with a spotter learned on the pod's cores (spot.py), mixed.

    FOLD_STREAM=pod FOLD_POD_WORDS=100000000 python pod/spot_pod.py 100000000 400,200,300 4 a40
        words to count | kinds of the counters | the spotter learns from every 4th word | a name for the files

Prints, per counter and for the counters together: the open half of the exam and the bits per word of
the held-out text, without and with the spotter, and the seconds by the clock of each stage (counting on
the card; the spotter's pass on the cores). Results: runs/spot_pod_<name>.json, and per counter
runs/spot_pod_<name>_<kinds>.pkl (word-by-word guesses, for mixing again later).
Rules: DEVLOG.md, "The target João set at 20:17, and the spotter".
"""
import os, sys, time, json, pickle
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch                                        # noqa: E402
import data as D, fast as FA, kinds_fast as KF, spot as S       # noqa: E402

LR = float(os.environ.get("SPOT_LR", "0.05"))
A0 = float(os.environ.get("SPOT_A0", "1.0"))
PASSES = int(os.environ.get("SPOT_PASSES", "1"))


def mixed(logs):
    return np.log2(np.exp2(np.array(logs)).mean(0))


def exam_logs(sp, half):
    """Word-by-word log2 guesses of every exam sentence, by the counter and with the spotter."""
    base, mine, sizes, names = [], [], [], []
    for name, pairs in D.blimp_pairs(half).items():
        names.append(name)
        sizes.append(len(pairs))
        for g, b in pairs:
            for sent in (g, b):
                p = sp.score_ids(sp.m.ids(["."] + sent), split=True)
                base.append(p[0] + p[1])
                mine.append(p[2] + p[3])
    return names, sizes, base, mine


def right(logs_list, names, sizes):
    """Share of pairs where the good sentence is more probable, per family, for counters mixed word by word."""
    n = len(logs_list[0])
    tot = np.array([mixed([l[i] for l in logs_list]).sum() for i in range(n)])
    ok = tot[0::2] > tot[1::2]
    res, at = {}, 0
    for name, k in zip(names, sizes):
        res[name] = float(ok[at:at + k].mean())
        at += k
    res["MEAN"] = float(np.mean([res[x] for x in names]))
    return res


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
    dev = FA.device()
    threads = FA.use_cores()
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    say("%d words, counters with %s kinds, spotter on every %s word, on %s and %d cores" % (
        n, Cs, "" if step == 1 else "%dth" % step, torch.cuda.get_device_name(0) if dev.type == "cuda" else "the processor", threads))
    t0 = time.time()
    sym = torch.from_numpy(train.astype(np.int32)).to(dev)
    counts = np.bincount(train, minlength=len(words))
    w = FA.Words(sym)
    co = KF.Company(sym, counts, words, seed=int(os.environ.get("FAST_SEED", "0")))
    sync()
    t_shared = time.time() - t0
    say("exact words counted and neighbours gathered: %.1f s" % t_shared)
    W = w.table()
    t_table = time.time() - t0 - t_shared
    res = {"tag": tag, "words": n, "counters": Cs, "step": step, "cores": threads, "device": str(dev), "lr": LR, "a0": A0, "passes": PASSES,
           "seconds_shared": t_shared, "seconds_word_table_to_host": t_table, "per": {}}
    base_e, mine_e, base_h, mine_h = [], [], [], []
    names = sizes = None
    for C in Cs:
        t1 = time.time()
        kind, end, _ = co.learn(C, threads, log=lambda *a: None)
        tk = torch.from_numpy(kind.astype(np.int32)).to(dev)
        is_end = FA.ends(kind, words, int(kind.max()) + 1)
        g = w.sums(tk)
        K = FA.Kinds(tk[sym.long()], torch.from_numpy(is_end).to(dev), 2 * (int(kind.max()) + 1))
        sync()
        t_count = time.time() - t1
        gt, Kt = g.table(), K.table()
        del g, K, tk
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        m = FA.counter(words, counts, kind, W, gt, Kt, is_end, end)
        t_host = time.time() - t1 - t_count
        sp = S.Spotter(m, a0=A0)
        t2 = time.time()
        for p in range(PASSES):
            nw, b0, b1, k0, k1 = sp.learn(train, starts, lr=LR, klr=LR, step=step, threads=threads)
        t_spot = time.time() - t2
        say("%d kinds: sorted and counted in %.1f s, tables to the host %.1f s, spotter's pass over %d words %.1f s by the clock (%.0f s of processor time) | kind %.4f to %.4f bits, word inside its kind %.4f to %.4f as it learned" % (
            m.C, t_count, t_host, nw, t_spot, sp.seconds, k0, k1, b0, b1))
        t3 = time.time()
        hs = FA.held_spans(len(held))
        hb = FA.score_all(m, held, hs)[1:]
        hm = sp.held_logs(held)
        names, sizes, eb, em = exam_logs(sp, half)
        base_e.append(eb); mine_e.append(em); base_h.append(hb); mine_h.append(hm)
        r0, r1 = right([eb], names, sizes), right([em], names, sizes)
        t0g, t1g = right(base_e, names, sizes), right(mine_e, names, sizes)
        say("   alone: open half %.2f, with the spotter %.2f | held-out %.4f, with the spotter %.4f bits per word | scored in %.0f s" % (
            100 * r0["MEAN"], 100 * r1["MEAN"], -hb.mean(), -hm.mean(), time.time() - t3))
        say("   counters so far together: open half %.2f, with the spotter %.2f | held-out %.4f, %.4f" % (
            100 * t0g["MEAN"], 100 * t1g["MEAN"], -mixed(base_h).mean(), -mixed(mine_h).mean()))
        res["per"][str(C)] = {"kinds": m.C, "seconds_count": t_count, "seconds_tables_to_host": t_host, "seconds_spotter": t_spot,
                              "processor_seconds_spotter": sp.seconds, "words_learned_from": nw,
                              "alone": [100 * r0["MEAN"], 100 * r1["MEAN"]], "together": [100 * t0g["MEAN"], 100 * t1g["MEAN"]],
                              "held_alone": [float(-hb.mean()), float(-hm.mean())], "held_together": [float(-mixed(base_h).mean()), float(-mixed(mine_h).mean())],
                              "families_together": {f: [100 * t0g[f], 100 * t1g[f]] for f in names}}
        pickle.dump({"names": names, "sizes": sizes, "exam_base": eb, "exam_spot": em, "held_base": hb, "held_spot": hm},
                    open(os.path.join(HERE, "runs", "spot_pod_%s_%d.pkl" % (tag, C)), "wb"))
        json.dump(res, open(os.path.join(HERE, "runs", "spot_pod_%s.json" % tag), "w"), indent=1)
        del sp, m, gt, Kt
    clock = t_shared + sum(v["seconds_count"] + v["seconds_spotter"] for v in res["per"].values())
    host = t_table + sum(v["seconds_tables_to_host"] for v in res["per"].values())
    say("ALL: %d counters together, open half %.2f without and %.2f with the spotter | counting %.1f s, spotter %.1f s, tables to the host %.1f s by the clock" % (
        len(Cs), res["per"][str(Cs[-1])]["together"][0], res["per"][str(Cs[-1])]["together"][1],
        t_shared + sum(v["seconds_count"] for v in res["per"].values()), sum(v["seconds_spotter"] for v in res["per"].values()), host))
    res["seconds_counting_and_spotter"] = clock
    json.dump(res, open(os.path.join(HERE, "runs", "spot_pod_%s.json" % tag), "w"), indent=1)


if __name__ == "__main__":
    main()
