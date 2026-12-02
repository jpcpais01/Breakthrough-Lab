"""Explain pairs of sentences: kinds, each witness's P(kind), the parts of the score."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, rules as R

def load(C=400, **kw):
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts)
    m = F.Fold(train, words, C=C, log=lambda *a: None, **kw)
    return m, train, held, words

def explain(m, nm, good, bad):
    tot = []
    for tag, toks in (("good", good), ("bad ", bad)):
        ids = m.ids(["."] + toks)
        parts = np.empty((len(ids) - 1, 2))
        lp = m.score_ids(ids, parts)
        wp = m.witness_probs(ids)
        tot.append(lp.sum())
        print("%s total %.2f" % (tag, lp.sum()))
        for j, w in enumerate(toks):
            print("    %-12s n=%-7d %3d [%-22s] kind %6.2f (%s)  word|kind %6.2f" %
                  (w, m.counts[ids[j + 1]], m.kind[ids[j + 1]], nm[m.kind[ids[j + 1]]][:22], parts[j, 0],
                   " ".join("%5.1f" % np.log2(max(p, 1e-30)) for p in wp[j]), parts[j, 1]))
    print("  -> %s\n" % ("RIGHT" if tot[0] > tot[1] else "WRONG"))

if __name__ == "__main__":
    m, train, held, words = load()
    nm = R.names(m.words, m.kind, m.counts, m.C)
    pairs = [l.split("|") for l in sys.argv[1:]]
    for g, b in pairs:
        explain(m, nm, g.split(), b.split())
