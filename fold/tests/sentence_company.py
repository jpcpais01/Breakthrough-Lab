"""Kinds by company: words sorted by which common words share their sentences (not their neighbours).

    from sentence_company import company_groups
    grp = company_groups(train, V0, sb, se, W=1000, G=200)   # group of every word id, G = seen too rarely
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _count(M, sym, sb, se, W, row, span):
    for p in range(len(sym)):
        r = row[sym[p]]
        if r < 0:
            continue
        for q in range(max(sb[p], p - span), min(se[p], p + span + 1)):
            if q < p - 1 or q > p + 1:              # company, not neighbours
                u = sym[q]
                if u < W:
                    M[r, u] += 1.0


def company_groups(train, V0, sb, se, W=1000, G=200, minc=20, dims=50, span=40, seed=0, log=print):
    from sklearn.cluster import KMeans
    cnt = np.bincount(train, minlength=V0)
    known = np.nonzero(cnt >= minc)[0]
    row = np.full(V0, -1, dtype=np.int64); row[known] = np.arange(len(known))
    M = np.zeros((len(known), W), dtype=np.float32)
    _count(M, train, sb, se, W, row, span)
    tot = M.sum()
    pr = M.sum(1, keepdims=True) / tot; pc = M.sum(0, keepdims=True) / tot
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.log2((M / tot) / (pr * pc))
    P[~np.isfinite(P)] = 0.0
    P = np.maximum(P, 0.0)                          # how surprising it is to share a sentence, never negative
    U, S, _ = np.linalg.svd(P, full_matrices=False)
    X = U[:, :dims] * np.sqrt(S[:dims])
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    lab = KMeans(n_clusters=G, n_init=1, random_state=seed, max_iter=50).fit_predict(X)
    grp = np.full(V0, G, dtype=np.int32); grp[known] = lab
    log("company groups: %d words in %d groups" % (len(known), G))
    return grp
