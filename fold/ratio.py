"""A chain of ratios: counting kinds with products all the way down (see DEVLOG.md, last exploration).

The n-gram mixes a long context with a shorter one. Here every longer context MULTIPLIES the
guess of the shorter one by a ratio, and one rule estimates every ratio:

    ratio = (seen + a * prior) / (expected + a)

seen     = how often kind k came after this context,
expected = how often it would have come if the context said no more than the shorter one
           (sightings of the context * the shorter context's guess for k),
prior    = what the kind that the longer context adds says on its own, as a pair with k
           (the same rule, with prior 1), measured against the coarse group of the nearest kind.

Seen often and as expected: ratio near seen / expected, the counts speak. Context never seen:
the ratio is the prior, so the far kind still votes. Expected many times and never seen: the
ratio falls toward zero, a veto. After the four nearest kinds, kinds up to eight back only
vote. Each step is scaled to sum to one. Nothing is trained.

pool > 0 (second version): before the ratio of a kind, the same rule is applied to coarse
CLASSES of the next kind (16, then 64 classes of kinds, grouped by what comes before them).
A long context has seen each single kind too rarely for an absence to mean anything; it has
seen a class of kinds often. So the far word chooses the class, and the near word chooses
the kind inside it.
"""
import os
import sys
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ANY = 511
MIX = np.uint64(0x9E3779B97F4A7C15)
S29 = np.uint64(29)
ZERO = np.uint64(0)


@njit(cache=True)
def hslot(keys, key):
    mask = np.uint64(keys.shape[0] - 1)
    h = key * MIX
    h ^= h >> S29
    s = h & mask
    while keys[s] != ZERO and keys[s] != key:
        s = (s + np.uint64(1)) & mask
    return s


@njit(cache=True)
def pack(m, a, b, c, d, k):
    """Key of (the m nearest kinds a b c d, farthest first; then kind k). Never zero."""
    n = np.uint64(9)
    key = np.uint64(m)
    key = (key << n) | np.uint64(a)
    key = (key << n) | np.uint64(b)
    key = (key << n) | np.uint64(c)
    key = (key << n) | np.uint64(d)
    key = (key << n) | np.uint64(k)
    return key


@njit(cache=True)
def depth(ks, i, is_end, D):
    """How many kinds before place i are in sight: back to the end mark of the sentence before, which is seen."""
    d = 0
    while d < D and i - d - 1 >= 0:
        d += 1
        if is_end[ks[i - d]]:
            break
    return d


@njit(cache=True)
def count_all(ks, is_end, grp, D, c0, c1, c2, keys, cnt, pairs, start, end, tg, tbase):
    """tg[q, k] = the class of kind k at coarseness q (as a target); tbase[q] = its first code in the keys."""
    for i in range(start, end):
        k = ks[i]
        c0[k] += 1
        dep = depth(ks, i, is_end, D)
        if dep < 1:
            continue
        x1 = ks[i - 1]
        c1[x1, k] += 1
        g = grp[x1]
        if dep >= 2:
            c2[ks[i - 2], x1, k] += 1
        for m in range(3, min(dep, 4) + 1):
            f4 = ks[i - 4] if m == 4 else 0
            for q in range(2 + tg.shape[0]):
                kk = k if q == 0 else (ANY if q == 1 else tbase[q - 2] + tg[q - 2, k])
                key = pack(m, f4, ks[i - 3], ks[i - 2], x1, kk)
                s = hslot(keys, key)
                keys[s] = key
                cnt[s] += 1
        for d in range(2, dep + 1):
            pairs[d - 2, ks[i - d], g, k] += 1.0


def pair_ratios(pairs, a):
    """(seen + a) / (expected + a): what the kind at distance d adds to the coarse group of the nearest kind."""
    R = np.empty(pairs.shape, dtype=np.float32)
    for j in range(pairs.shape[0]):
        c = pairs[j]
        fg = c.sum(2)
        gk = c.sum(0)
        g = np.maximum(gk.sum(1), 1.0)
        e = fg[:, :, None] * (gk / g[:, None])[None]
        R[j] = (c + a) / (e + a)
    return R


@njit(cache=True)
def guess(ks, i, is_end, grp, C, p0, c1, n1, c2, n2, keys, cnt, R, a, w2, w34, wfar, out, lv,
          tg, tbase, tsize, toff, c1p, c2p, mass, rr):
    """out[k] = P(kind k at place i | the kinds before it in its sentence)."""
    D = R.shape[0] + 1
    dep = depth(ks, i, is_end, D)
    for k in range(C):
        out[k] = p0[k]
    if dep < 1:
        return
    x1 = ks[i - 1]
    g = grp[x1]
    for m in range(1, min(dep, 4) + 1):
        f = ks[i - m]
        f4 = ks[i - 4] if m == 4 else 0
        if m == 1:
            t = float(n1[x1])
        elif m == 2:
            t = float(n2[f, x1])
        else:
            s = hslot(keys, pack(m, f4, ks[i - 3], ks[i - 2], x1, ANY))
            t = float(cnt[s]) if keys[s] != ZERO else 0.0
        if t > 0.0:
            for q in range(tg.shape[0]):       # classes of the next kind, coarse first
                S = tsize[q]
                for j in range(S):
                    mass[j] = 0.0
                for k in range(C):
                    mass[tg[q, k]] += out[k]
                for j in range(S):
                    if m == 1:
                        c = float(c1p[x1, toff[q] + j])
                    elif m == 2:
                        c = float(c2p[f, x1, toff[q] + j])
                    else:
                        s = hslot(keys, pack(m, f4, ks[i - 3], ks[i - 2], x1, tbase[q] + j))
                        c = float(cnt[s]) if keys[s] != ZERO else 0.0
                    rr[j] = (c + a) / (t * mass[j] + a)
                z = 0.0
                for k in range(C):
                    out[k] *= rr[tg[q, k]]
                    z += out[k]
                for k in range(C):
                    out[k] /= z
        w = 0.0 if m == 1 else (w2 if m == 2 else w34)
        z = 0.0
        for k in range(C):
            if t == 0.0:
                c = 0.0
            elif m == 1:
                c = float(c1[x1, k])
            elif m == 2:
                c = float(c2[f, x1, k])
            else:
                s = hslot(keys, pack(m, f4, ks[i - 3], ks[i - 2], x1, k))
                c = float(cnt[s]) if keys[s] != ZERO else 0.0
            prior = 1.0 if m == 1 else R[m - 2, f, g, k] ** w
            lv[k] = out[k] * (c + a * prior) / (t * out[k] + a)
            z += lv[k]
        for k in range(C):
            out[k] = lv[k] / z
    if wfar > 0.0:
        for d in range(5, dep + 1):
            f = ks[i - d]
            z = 0.0
            for k in range(C):
                out[k] *= R[d - 2, f, g, k] ** wfar
                z += out[k]
            for k in range(C):
                out[k] /= z


@njit(cache=True)
def logs(ks, start, end, is_end, grp, C, p0, c1, n1, c2, n2, keys, cnt, R, a, w2, w34, wfar, res,
         tg, tbase, tsize, toff, c1p, c2p):
    out = np.zeros(C)
    lv = np.zeros(C)
    mass = np.zeros(128)
    rr = np.zeros(128)
    for i in range(start, end):
        guess(ks, i, is_end, grp, C, p0, c1, n1, c2, n2, keys, cnt, R, a, w2, w34, wfar, out, lv,
              tg, tbase, tsize, toff, c1p, c2p, mass, rr)
        res[i - start] = np.log2(max(out[ks[i]], 1e-300))


class Ratio:
    """A Fold model with folding off whose guess of the next kind is the chain of ratios."""

    SIZES = (16, 64)

    def __init__(self, model, train, a=2.0, a_pair=2.0, w2=1.0, w34=1.0, wfar=0.5, reach=8, bits=26, tables=None, pool=0, near=2):
        assert len(model.lam) == 1, "kinds only"
        self.m = model
        self.ids = model.ids
        C = self.C = model.C
        assert C <= 400
        self.grp = model.gmap[near, :C].astype(np.int32)   # the nearest kind as the votes see it: 16 groups (2) or 64 (1)
        self.a, self.w2, self.w34, self.wfar = a, w2, w34, wfar
        if tables is None:
            import kinds as K
            ks = model.kind[train].astype(np.int32)
            # classes of a kind as a TARGET: grouped by what comes one and two words before it
            sizes = tuple(pool) if isinstance(pool, (tuple, list)) else self.SIZES[:pool]
            pool = len(sizes)
            assert sum(sizes) <= ANY - 400
            tg = np.zeros((pool, C), dtype=np.int32)
            for q in range(pool):
                tg[q] = K.coarsen(ks[::-1].copy(), C, sizes[q])
            tsize = np.array(sizes, dtype=np.int64)
            toff = np.concatenate([[0], np.cumsum(tsize)[:-1]]).astype(np.int64) if pool else np.zeros(0, dtype=np.int64)
            tbase = (400 + toff).astype(np.int64)
            c0 = np.zeros(C)
            c1 = np.zeros((C, C), dtype=np.float32)
            c2 = np.zeros((C, C, C), dtype=np.float32)
            keys = np.zeros(1 << bits, dtype=np.uint64)
            cnt = np.zeros(1 << bits, dtype=np.int32)
            pairs = np.zeros((reach - 1, C, int(self.grp.max()) + 1, C), dtype=np.float32)
            count_all(ks, model.is_end, self.grp, reach, c0, c1, c2, keys, cnt, pairs, 0, len(ks), tg, tbase)
            T = max(int(tsize.sum()), 1)
            hot = np.zeros((C, T), dtype=np.float32)
            for q in range(pool):
                hot[np.arange(C), toff[q] + tg[q]] = 1.0
            c1p = c1 @ hot
            c2p = (c2.reshape(C * C, C) @ hot).reshape(C, C, T)
            tables = (c0, c1, c2, keys, cnt, pairs, tg, tbase, tsize, toff, c1p, c2p)
        self.tables = tables
        c0, c1, c2, keys, cnt, pairs = tables[:6]
        self.p0 = (c0 + 1.0) / (c0.sum() + C)
        self.n1 = c1.sum(1).astype(np.float64)
        self.n2 = c2.sum(2).astype(np.float64)
        self.R = pair_ratios(pairs, a_pair)

    def kind_logs(self, sym):
        m = self.m
        ks = m.kind[np.asarray(sym, dtype=np.int32)].astype(np.int32)
        res = np.empty(len(ks) - 1)
        c0, c1, c2, keys, cnt, pairs, tg, tbase, tsize, toff, c1p, c2p = self.tables
        logs(ks, 1, len(ks), m.is_end, self.grp, self.C, self.p0, c1, self.n1, c2, self.n2, keys, cnt, self.R,
             self.a, self.w2, self.w34, self.wfar, res, tg, tbase, tsize, toff, c1p, c2p)
        return res

    def score_ids(self, sym, parts=None):
        if parts is None:
            parts = np.empty((len(sym) - 1, 2))
        self.m.score_ids(sym, parts)
        parts[:, 0] = self.kind_logs(sym)
        return parts.sum(1)

    def score_words(self, toks):
        return self.score_ids(self.ids(toks))
