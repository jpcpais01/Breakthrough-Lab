"""Which single kind does a pair stand in for?

A pair of neighbours (A, B) on the stack keeps company: the item to its
left and the word to its right. So does every single item. The pair is
proposed to fold into the kind Z whose company is nearest to its own, on
both sides at once:

    distance(AB, Z) = KL(left of AB || left of Z) + KL(right of AB || right of Z)

When Z is B itself, the places where B stands right after A do not count
as B's left company (and likewise for Z = A on the right): the question
is whether B stands alone where the pair stands.

This only proposes. Whether a proposed fold is kept is decided by
prediction on unseen text (search.py).
"""
import numpy as np
import rules as RL


def company(ks, X, C, T, is_end, minpair, alpha=5.0, fair=False):
    """X = what the predictor is shown (rules.tops) for the kinds ks under the rule table T.
    Returns the candidate pairs (A, B), their counts, the distance to every kind (pairs x C)."""
    NI = T.shape[0]
    n = len(ks)
    B = X[:, 1].astype(np.int64)
    A = X[:, 2].astype(np.int64)
    P = X[:, 3].astype(np.int64)
    N = ks.astype(np.int64)
    W = NI + 1
    # single items: left[Z, x] = how often x stood left of Z (Z on top), right[Z, y] = how often y came next
    okb = B < NI
    left = np.bincount(B[okb] * W + A[okb], minlength=W * W).reshape(W, W).astype(np.float64)
    right = np.bincount(B[okb] * C + N[okb], minlength=W * C).reshape(W, C).astype(np.float64)
    pair = left[:NI, :NI].T                                       # pair[A, B]
    cand = (pair >= minpair) & (T < 0)
    cand[is_end[:NI]] = False
    cand[:, is_end[:NI]] = False
    pairs = np.argwhere(cand)
    ids = np.full((W, W), -1, dtype=np.int64)
    ids[pairs[:, 0], pairs[:, 1]] = np.arange(len(pairs))
    pid = ids[np.minimum(A, NI), np.minimum(B, NI)]
    on = pid >= 0
    m = len(pairs)
    PL = np.bincount(pid[on] * W + P[on], minlength=m * W).reshape(m, W).astype(np.float64)
    PR = np.bincount(pid[on] * C + N[on], minlength=m * C).reshape(m, C).astype(np.float64)
    cnt = PL.sum(1)
    pl = PL / cnt[:, None]
    pr = PR / cnt[:, None]
    ul = left.sum(0) / left.sum() + 1e-12
    ur = right.sum(0) / right.sum() + 1e-12
    lt = left[:C].sum(1)                                          # only plain kinds can be the answer
    rt = right[:C].sum(1)
    ql = np.log((left[:C] + alpha * ul) / (lt[:, None] + alpha))
    qr = np.log((right[:C] + alpha * ur) / (rt[:, None] + alpha))
    hl = (pl * np.log(np.maximum(pl, 1e-300))).sum(1)
    hr = (pr * np.log(np.maximum(pr, 1e-300))).sum(1)
    DL = hl[:, None] - pl @ ql.T                                  # pairs x C
    DR = hr[:, None] - pr @ qr.T
    a, b = pairs[:, 0], pairs[:, 1]
    # Z = B: B's left company without the places right after A
    ib = np.nonzero(b < C)[0]
    bb, ab, cb = b[ib], a[ib], cnt[ib]
    lb = left[bb].copy()
    lb[np.arange(len(ib)), ab] = np.maximum(lb[np.arange(len(ib)), ab] - cb, 0.0)
    tb = lb.sum(1)
    q = np.log((lb + alpha * ul) / (tb[:, None] + alpha))
    DL[ib, bb] = hl[ib] - (pl[ib] * q).sum(1)
    # Z = A: A's right company without the places where B came next
    ia = np.nonzero((a < C) & (b < C))[0]
    aa, ba, ca = a[ia], b[ia], cnt[ia]
    ra = right[aa].copy()
    ra[np.arange(len(ia)), ba] = np.maximum(ra[np.arange(len(ia)), ba] - ca, 0.0)
    ta = ra.sum(1)
    q = np.log((ra + alpha * ur) / (ta[:, None] + alpha))
    DR[ia, aa] = hr[ia] - (pr[ia] * q).sum(1)
    if fair:
        # a pair seen only a few times looks farther from every kind than it is (its own
        # company is a small sample); take off the expected excess, (contexts seen - 1) / 2n
        DL = DL - ((PL > 0).sum(1)[:, None] - 1.0) / (2.0 * cnt[:, None])
        DR = DR - ((PR > 0).sum(1)[:, None] - 1.0) / (2.0 * cnt[:, None])
    D = (DL + DR) / np.log(2.0)
    weak = (lt < 5 * alpha) | (rt < 5 * alpha)                   # kinds seen too rarely to judge
    D[:, weak] = np.inf
    D[:, is_end[:C]] = np.inf
    return pairs, cnt, D, DL / np.log(2.0), DR / np.log(2.0)
