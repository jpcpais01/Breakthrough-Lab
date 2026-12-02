"""Explain pairs of sentences: kinds, what each reading says about the kind, the parts of the score.

    python tests/explain.py rules.npy|off "good sentence|bad sentence" ...
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, rules as R


def explain(m, nm, good, bad):
    tot = []
    for tag, toks in (("good", good), ("bad ", bad)):
        ids = m.ids(["."] + toks)
        parts = np.empty((len(ids) - 1, 2))
        lp = m.score_ids(ids, parts)
        wp = m.witness_probs(ids)
        ks = m.kind[ids].astype(np.int32)
        X = m.stack(ks)
        tot.append(lp.sum())
        print("%s total %.2f" % (tag, lp.sum()))
        for j, w in enumerate(toks):
            st = " | ".join(nm[X[j + 1, s]].split("/")[0] for s in range(4, 0, -1) if X[j + 1, s] < m.NI)
            print("    %-10s [%-12s] kind %6.2f (plain %5.1f, folded %5.1f)  word|kind %6.2f   seen: %s" %
                  (w, nm[m.kind[ids[j + 1]]][:12], parts[j, 0], np.log2(max(wp[j, 0], 1e-30)),
                   np.log2(max(wp[j, -1], 1e-30)), parts[j, 1], st))
    print("  -> %s\n" % ("RIGHT" if tot[0] > tot[1] else "WRONG"))


if __name__ == "__main__":
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts)
    T = None if sys.argv[1] == "off" else np.load(sys.argv[1])
    m = F.Fold(train, words, C=400, rules=T, log=lambda *a: None, trust=float(os.environ.get("TRUST", "0.5")))
    nm = R.names(m.words, m.kind, m.counts, m.C)
    nm = nm + [x + "+" for x in nm] + ["-"]
    for arg in sys.argv[2:]:
        g, b = arg.split("|")
        explain(m, nm, g.split(), b.split())
