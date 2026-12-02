"""Look inside single BLiMP pairs: kinds and the two parts of every word's score."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, rules as R

def load(words_n=None, C=400):
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts, words_n)
    m = F.Fold(train, words, C=C, log=lambda *a: None)
    return m, train, held

def explain(m, nm, good, bad):
    for tag, toks in (("good", good), ("bad ", bad)):
        ids = m.ids(["."] + toks)
        parts = np.empty((len(ids) - 1, 2))
        lp = m.score_ids(ids, parts)
        print("%s total %.2f" % (tag, lp.sum()))
        for j, w in enumerate(toks):
            print("    %-14s seen %7d  kind %3d [%-28s]  kind %6.2f  word|kind %6.2f" %
                  (w, m.counts[ids[j + 1]], m.kind[ids[j + 1]], nm[m.kind[ids[j + 1]]][:28], parts[j, 0], parts[j, 1]))

if __name__ == "__main__":
    name = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    m, train, held = load()
    nm = R.names(m.words, m.kind, m.counts, m.C)
    pairs = D.blimp_pairs("dev")[name]
    for good, bad in pairs[:k]:
        explain(m, nm, good, bad)
        print()
