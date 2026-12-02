"""The chain of ratios (ratio.py) on any reading of the sentence: the plain words, or the folded stack.

ratio.py reads its context from the kinds of the words before. Here the context of every
word is a row of items, nearest first: the kinds of the last words (reading "plain"), or the
top items of Fold's stack (reading = a rule table), where a folded phrase is one item and a
word that still waits for its head sits under it. The rule is the same at every level:

    ratio = (seen + a * prior) / (expected + a)

first for classes of the next kind (so that a long context has seen them often enough to say
"never"), then for single kinds. Nothing is trained.
"""
import os
import sys
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rules as RL
from ratio import hslot, pair_ratios

ANY = 511
ZERO = np.uint64(0)
B10 = np.uint64(10)
B9 = np.uint64(9)


@njit(cache=True)
def pack(m, a, b, c, d, k):
    """Key of (m items a b c d, farthest first; then target code k). Items below 1024, codes below 512. Never zero."""
    key = np.uint64(m)
    key = (key << B10) | np.uint64(a)
    key = (key << B10) | np.uint64(b)
    key = (key << B10) | np.uint64(c)
    key = (key << B10) | np.uint64(d)
    key = (key << B9) | np.uint64(k)
    return key


@njit(cache=True)
def plain_ctx(ks, is_end, none, out):
    """out[i, j] = the kind j + 1 words before word i, back to the end mark of the sentence before; then none."""
    D = out.shape[1]
    for i in range(len(ks)):
        d = 0
        while d < D and i - d - 1 >= 0:
            out[i, d] = ks[i - d - 1]
            d += 1
            if is_end[ks[i - d]]:
                break
        for j in range(d, D):
            out[i, j] = none


@njit(cache=True)
def depth(ctx, i, none):
    D = ctx.shape[1]
    d = 0
    while d < D and ctx[i, d] != none:
        d += 1
    return d


@njit(cache=True)
def count_all(ks, ctx, none, grp, c0, c1, c2, keys, cnt, pairs, tg, tbase):
    for i in range(len(ks)):
        k = ks[i]
        c0[k] += 1
        dep = depth(ctx, i, none)
        if dep < 1:
            continue
        x1 = ctx[i, 0]
        c1[x1, k] += 1
        g = grp[x1]
        if dep >= 2:
            c2[ctx[i, 1], x1, k] += 1
        for m in range(3, min(dep, 4) + 1):
            f4 = ctx[i, 3] if m == 4 else 0
            for q in range(2 + tg.shape[0]):
                kk = k if q == 0 else (ANY if q == 1 else tbase[q - 2] + tg[q - 2, k])
                key = pack(m, f4, ctx[i, 2], ctx[i, 1], x1, kk)
                s = hslot(keys, key)
                keys[s] = key
                cnt[s] += 1
        for d in range(2, dep + 1):
            pairs[d - 2, ctx[i, d - 1], g, k] += 1.0


@njit(cache=True)
def guess(ctx, i, none, grp, C, p0, c1, n1, c2, n2, keys, cnt, R, a, w2, w34, wfar, out, lv,
          tg, tbase, tsize, toff, c1p, c2p, mass, rr):
    """out[k] = P(kind k at place i | the items in sight)."""
    dep = depth(ctx, i, none)
    for k in range(C):
        out[k] = p0[k]
    if dep < 1:
        return
    x1 = ctx[i, 0]
    g = grp[x1]
    for m in range(1, min(dep, 4) + 1):
        f = ctx[i, m - 1]
        f4 = ctx[i, 3] if m == 4 else 0
        if m == 1:
            t = float(n1[x1])
        elif m == 2:
            t = float(n2[f, x1])
        else:
            s = hslot(keys, pack(m, f4, ctx[i, 2], ctx[i, 1], x1, ANY))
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
                        s = hslot(keys, pack(m, f4, ctx[i, 2], ctx[i, 1], x1, tbase[q] + j))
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
                s = hslot(keys, pack(m, f4, ctx[i, 2], ctx[i, 1], x1, k))
                c = float(cnt[s]) if keys[s] != ZERO else 0.0
            prior = 1.0 if m == 1 else R[m - 2, f, g, k] ** w
            lv[k] = out[k] * (c + a * prior) / (t * out[k] + a)
            z += lv[k]
        for k in range(C):
            out[k] = lv[k] / z
    if wfar > 0.0:
        for d in range(5, dep + 1):
            f = ctx[i, d - 1]
            z = 0.0
            for k in range(C):
                out[k] *= R[d - 2, f, g, k] ** wfar
                z += out[k]
            for k in range(C):
                out[k] /= z


@njit(cache=True)
def logs(ks, ctx, start, none, grp, C, p0, c1, n1, c2, n2, keys, cnt, R, a, w2, w34, wfar, res,
         tg, tbase, tsize, toff, c1p, c2p):
    out = np.zeros(C)
    lv = np.zeros(C)
    mass = np.zeros(128)
    rr = np.zeros(128)
    for i in range(start, len(ks)):
        guess(ctx, i, none, grp, C, p0, c1, n1, c2, n2, keys, cnt, R, a, w2, w34, wfar, out, lv,
              tg, tbase, tsize, toff, c1p, c2p, mass, rr)
        res[i - start] = np.log2(max(out[ks[i]], 1e-300))


@njit(cache=True)
def count_stack(ks, ctx, none, sx, none_s, grp, spairs):
    """spairs[j, s, g, k]: stack item s at place j from the top, the nearest plain kind in group g, then kind k."""
    for i in range(len(ks)):
        if ctx[i, 0] == none:
            continue
        g = grp[ctx[i, 0]]
        for j in range(spairs.shape[0]):
            s = sx[i, j]
            if s != none_s:
                spairs[j, s, g, ks[i]] += 1.0


@njit(cache=True)
def logs_votes(ks, ctx, start, none, grp, C, p0, c1, n1, c2, n2, keys, cnt, R, a, w2, w34, wfar, res,
               tg, tbase, tsize, toff, c1p, c2p, sx, none_s, Rs, ws):
    """As logs; then every item of the folded stack that is not simply the plain word at its place votes."""
    out = np.zeros(C)
    lv = np.zeros(C)
    mass = np.zeros(128)
    rr = np.zeros(128)
    for i in range(start, len(ks)):
        guess(ctx, i, none, grp, C, p0, c1, n1, c2, n2, keys, cnt, R, a, w2, w34, wfar, out, lv,
              tg, tbase, tsize, toff, c1p, c2p, mass, rr)
        if ctx[i, 0] != none:
            g = grp[ctx[i, 0]]
            for j in range(Rs.shape[0]):
                s = sx[i, j]
                if s == none_s or s == ctx[i, j]:
                    continue
                z = 0.0
                for k in range(C):
                    out[k] *= Rs[j, s, g, k] ** ws
                    z += out[k]
                for k in range(C):
                    out[k] /= z
        res[i - start] = np.log2(max(out[ks[i]], 1e-300))


class Chain:
    """A kinds-only Fold model whose guess of the next kind is the chain of ratios over a reading.

    reading: "plain" (the kinds of the last `reach` words) or a rule table (the top items of the folded stack)."""

    def __init__(self, model, train, reading="plain", a=3.0, a_pair=2.0, w2=0.5, w34=0.3, wfar=0.3, reach=8,
                 classes=(64,), near=2, bits=26, votes=None, ws=0.5, top=3):
        import kinds as K
        assert len(model.lam) == 1, "kinds only"
        self.m, self.ids = model, model.ids
        C = self.C = model.C
        assert C <= 400
        self.T = None if isinstance(reading, str) else reading
        if self.T is None:
            self.none, self.reach = C, reach
            self.grp = np.append(model.gmap[near, :C], model.gmap[near, :C].max() + 1).astype(np.int32)
        else:
            self.none, self.reach = model.none, RL.XMAX
            self.grp = model.gmap[near].astype(np.int32)
        NI = self.none + 1
        assert NI <= 1024
        self.a, self.w2, self.w34, self.wfar = a, w2, w34, wfar
        ks = model.kind[train].astype(np.int32)
        ctx = self.ctx_of(ks)
        pool = len(classes)
        assert sum(classes) <= ANY - 400
        tg = np.zeros((pool, C), dtype=np.int32)
        for q in range(pool):
            tg[q] = K.coarsen(ks[::-1].copy(), C, classes[q])
        tsize = np.array(classes, dtype=np.int64)
        toff = np.concatenate([[0], np.cumsum(tsize)[:-1]]).astype(np.int64) if pool else np.zeros(0, dtype=np.int64)
        tbase = (400 + toff).astype(np.int64)
        c0 = np.zeros(C)
        c1 = np.zeros((NI, C), dtype=np.float32)
        c2 = np.zeros((NI, NI, C), dtype=np.float32)
        keys = np.zeros(1 << bits, dtype=np.uint64)
        cnt = np.zeros(1 << bits, dtype=np.int32)
        pairs = np.zeros((self.reach - 1, NI, int(self.grp.max()) + 1, C), dtype=np.float32)
        count_all(ks, ctx, self.none, self.grp, c0, c1, c2, keys, cnt, pairs, tg, tbase)
        T = max(int(tsize.sum()), 1)
        hot = np.zeros((C, T), dtype=np.float32)
        for q in range(pool):
            hot[np.arange(C), toff[q] + tg[q]] = 1.0
        self.c1p = c1 @ hot
        self.c2p = (c2.reshape(NI * NI, C) @ hot).reshape(NI, NI, T)
        self.tabs = (c1, c2, keys, cnt)
        self.tg, self.tbase, self.tsize, self.toff = tg, tbase, tsize, toff
        self.p0 = (c0 + 1.0) / (c0.sum() + C)
        self.n1 = c1.sum(1).astype(np.float64)
        self.n2 = c2.sum(2).astype(np.float64)
        self.R = pair_ratios(pairs, a_pair)
        self.filled = int((keys != ZERO).sum())
        # reading "plain" with votes = a rule table: the top items of the folded stack vote on top of the plain chain
        self.V, self.ws = votes, ws
        if votes is not None:
            assert self.T is None
            sx = self.stack_of(ks, top)
            spairs = np.zeros((top, model.none + 1, int(self.grp.max()) + 1, C), dtype=np.float32)
            count_stack(ks, ctx, self.none, sx, model.none, self.grp, spairs)
            self.Rs = pair_ratios(spairs, a_pair)

    def stack_of(self, ks, top=3):
        X = np.zeros((len(ks), RL.WIDTH), dtype=np.int16)
        RL.tops(np.asarray(ks, dtype=np.int32), self.V, self.m.is_end, self.m.none, X)
        return np.ascontiguousarray(X[:, 1:1 + top])

    def ctx_of(self, ks):
        ks = np.asarray(ks, dtype=np.int32)
        if self.T is None:
            ctx = np.empty((len(ks), self.reach), dtype=np.int16)
            plain_ctx(ks, self.m.is_end, self.none, ctx)
            return ctx
        X = np.zeros((len(ks), RL.WIDTH), dtype=np.int16)
        RL.tops(ks, self.T, self.m.is_end, self.none, X)
        return np.ascontiguousarray(X[:, 1:1 + RL.XMAX])

    def kind_logs(self, sym):
        ks = self.m.kind[np.asarray(sym, dtype=np.int32)].astype(np.int32)
        ctx = self.ctx_of(ks)
        res = np.empty(len(ks) - 1)
        c1, c2, keys, cnt = self.tabs
        if self.V is not None:
            sx = self.stack_of(ks, self.Rs.shape[0])
            logs_votes(ks, ctx, 1, self.none, self.grp, self.C, self.p0, c1, self.n1, c2, self.n2, keys, cnt, self.R,
                       self.a, self.w2, self.w34, self.wfar, res, self.tg, self.tbase, self.tsize, self.toff, self.c1p, self.c2p,
                       sx, self.m.none, self.Rs, self.ws)
            return res
        logs(ks, ctx, 1, self.none, self.grp, self.C, self.p0, c1, self.n1, c2, self.n2, keys, cnt, self.R,
             self.a, self.w2, self.w34, self.wfar, res, self.tg, self.tbase, self.tsize, self.toff, self.c1p, self.c2p)
        return res

    def score_ids(self, sym, parts=None):
        if parts is None:
            parts = np.empty((len(sym) - 1, 2))
        self.m.score_ids(sym, parts)
        parts[:, 0] = self.kind_logs(sym)
        return parts.sum(1)

    def score_words(self, toks):
        return self.score_ids(self.ids(toks))
