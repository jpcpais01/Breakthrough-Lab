"""Check on the 5-gram contestant: the same exact-word 5-gram, but with every spelling in its
vocabulary (as Fold has), on BLiMP dev. Also counts ties.

    python tests/words_only.py
"""
import sys, os, numpy as np
from numba import njit
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, kn


@njit(cache=True)
def lit(wk, wc, wt, w1, w2, w3, wnk, sym, V):
    s = 0.0
    for i in range(1, len(sym)):
        s += np.log2(kn.prob(wk, wc, wt, w1, w2, w3, wnk, sym, i, 0, sym[i], V))
    return s


fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
res, ties, tk = [], 0, 0
n = 0
for name, pairs in D.blimp_pairs("dev").items():
    ok = 0
    for good, bad in pairs:
        ig, ib = model.ids(["."] + good), model.ids(["."] + bad)
        g = lit(*model.W.t(), ig, model.V); b = lit(*model.W.t(), ib, model.V)
        ok += g > b
        ties += g == b
        tk += model.score_ids(ig).sum() == model.score_ids(ib).sum()
        n += 1
    res.append(ok / len(pairs))
print("exact-word 5-gram with all %d spellings: BLiMP dev %.4f; ties %d of %d pairs (kinds model: %d ties)" % (model.V, np.mean(res), ties, n, tk))
