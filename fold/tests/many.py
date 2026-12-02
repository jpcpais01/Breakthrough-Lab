"""Many counters together: kinds-only models with different numbers of kinds, combined.

    python tests/many.py score 300          # build the model with 300 kinds, keep its word-by-word guesses
    python tests/many.py combine 200 400 800
    FOLD_STREAM=big MANY_WORDS=30000000 MANY_TAG=big MANY_ORDER=400,200,300,100 python tests/many.py score 300   # the same on 30M words

Two ways to combine, both reported: the average of the guesses word by word (a mixture),
and the average of their logs (a product, not rescaled; enough to compare two sentences).
Ties count as wrong, as everywhere.
"""
import sys, os, time, pickle, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs")
ORDER = [400, 200, 800, 100, 300, 600]
WORDS = int(os.environ["MANY_WORDS"]) if os.environ.get("MANY_WORDS") else None     # count only the first N words
TAG = os.environ.get("MANY_TAG", "")                                                  # names the saved guesses of a second set
if os.environ.get("MANY_ORDER"):
    ORDER = [int(x) for x in os.environ["MANY_ORDER"].split(",")]


def held_logs(model, held, chunk=50_000):
    out = []
    for s in range(0, len(held) - 1, chunk):
        seg = held[max(0, s - 64):s + chunk + 1]
        lp = model.score_ids(seg)
        skip = len(seg) - 1 - min(chunk, len(held) - 1 - s)
        out.append(lp[skip:])
    return np.concatenate(out)


def score(C):
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts, WORDS)
    t0 = time.process_time()
    model = F.Fold(train, words, C=C, rules=None, log=lambda *a: None)
    cpu = time.process_time() - t0
    res = {"C": C, "kinds": model.C, "cpu_seconds": cpu, "wall_seconds": model.seconds, "held": held_logs(model, held), "pairs": {}}
    for name, pairs in D.blimp_pairs("dev").items():
        res["pairs"][name] = [(model.score_words(["."] + g), model.score_words(["."] + b)) for g, b in pairs]
    own = np.mean([np.mean([g.sum() > b.sum() for g, b in v]) for v in res["pairs"].values()])
    print("%d kinds: built in %.0f s of processor time (%.0f s by the clock) | %.4f bits per word | open half of the exam %.4f" % (
        model.C, cpu, model.seconds, -res["held"].mean(), own), flush=True)
    pickle.dump(res, open(os.path.join(RUNS, "many_%s%d.pkl" % (TAG, C)), "wb"))


def combine(Cs, quiet=False):
    rs = [pickle.load(open(os.path.join(RUNS, "many_%s%d.pkl" % (TAG, C)), "rb")) for C in Cs]
    mix_ok, prod_ok = [], []
    for name in rs[0]["pairs"]:
        m_ok = p_ok = 0
        n = len(rs[0]["pairs"][name])
        for i in range(n):
            g = np.array([r["pairs"][name][i][0] for r in rs])       # models x words, log2
            b = np.array([r["pairs"][name][i][1] for r in rs])
            m_ok += np.log2(np.exp2(g).mean(0)).sum() > np.log2(np.exp2(b).mean(0)).sum()
            p_ok += g.mean(0).sum() > b.mean(0).sum()
        mix_ok.append(m_ok / n)
        prod_ok.append(p_ok / n)
    h = np.array([r["held"] for r in rs])
    bits = -np.log2(np.exp2(h).mean(0)).mean()
    cpu = sum(r["cpu_seconds"] for r in rs)
    if not quiet:
        print("%-28s %5.1f core-minutes | exam, open half: mixture %.4f, product %.4f | mixture %.4f bits per word" % (
            "+".join(str(c) for c in Cs), cpu / 60, np.mean(mix_ok), np.mean(prod_ok), bits), flush=True)
    return float(np.mean(mix_ok)), float(np.mean(prod_ok)), float(bits), cpu


def summary(Cs):
    """The same numbers as a file, for pod/race.py: each counter alone and the counters together."""
    import json
    order = [c for c in ORDER if c in Cs]
    out = {"order": order, "alone": {}, "together": []}
    for c in order:
        r = pickle.load(open(os.path.join(RUNS, "many_%s%d.pkl" % (TAG, c)), "rb"))
        m, p, bits, cpu = combine([c], quiet=True)
        out["alone"][str(c)] = {"exam": m, "bits": bits, "cpu_seconds": cpu, "wall_seconds": r["wall_seconds"]}
    for k in range(2, len(order) + 1):
        m, p, bits, cpu = combine(order[:k], quiet=True)
        out["together"].append({"counters": order[:k], "mixture": m, "product": p, "bits": bits, "cpu_seconds": cpu})
    json.dump(out, open(os.path.join(RUNS, "many_%ssummary.json" % TAG), "w"), indent=1)
    print(json.dumps(out["together"][-1] if out["together"] else out["alone"]), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(int(sys.argv[2]))
    elif sys.argv[1] == "summary":
        summary([int(x) for x in sys.argv[2:]])
    else:
        Cs = [int(x) for x in sys.argv[2:]]
        print("each alone:")
        for c in sorted(Cs):
            combine([c])
        order = [c for c in ORDER if c in Cs]              # fixed before any result: no choosing of subsets
        print("together, added in the order fixed beforehand (%s):" % ", ".join(str(c) for c in order))
        for k in range(2, len(order) + 1):
            combine(order[:k])
