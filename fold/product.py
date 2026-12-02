"""Back off to a product. The third exploration after the verdict (see DEVLOG.md).

The n-gram is a mixture: when a context of m kinds is rare it hands its guess down to the
nearest m - 1 kinds, and the kind that was dropped is forgotten. A mixture can not say
"never": what the shorter context allows always comes back with a share. Here the dropped
kind keeps a vote of its own. Before the counts of the longer context speak, the guess of
the shorter context is multiplied, kind by kind, by

    ratio(f at distance d, k) ** w,     ratio = (seen + a) / (expected + a)

where seen = how often kind k came d places after kind f, expected = the same if the far
kind made no difference (given the coarse group of the kind just before, so that the far
kind is not counted for what the near one already says), and a is a small count that keeps
rare pairs near 1. Then it is scaled to sum to one. A pair that was expected often and never seen is close to a veto,
whatever stands between. Nothing is trained: three tables of pairs, counted once.
"""
import os
import sys
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kn                                         # noqa: E402
import chain as CH                                # noqa: E402
import fold as F                                  # noqa: E402


@njit(cache=True)
def pair_counts(ks, X, C, D, grp, start, end, out):
    """out[d - 2, f, g, k] = how often kind k came with kind f at distance d (d = 2 .. D) and with
    a kind of coarse group g just before it, in the same sentence."""
    for i in range(start, end):
        n = X[i, 1]
        if n < 0 or n >= C:
            continue
        g = grp[n]
        for d in range(2, D + 1):
            f = X[i, d]
            if 0 <= f < C:
                out[d - 2, f, g, ks[i]] += 1.0


def ratios(counts, a, w):
    """((seen + a) / (expected + a)) ** w for every distance. Expected: as if, given the coarse
    group of the kind just before, the far kind made no difference."""
    R = np.empty(counts.shape, dtype=np.float32)
    for j in range(counts.shape[0]):
        c = counts[j]                                  # f, g, k
        fg = c.sum(2)                                  # f, g
        gk = c.sum(0)                                  # g, k
        g = np.maximum(gk.sum(1), 1.0)                 # g
        e = fg[:, :, None] * (gk / g[:, None])[None]
        R[j] = ((c + a) / (e + a)) ** w
    return R


@njit(cache=True)
def prob_all_prod(keys, cnt, tot, n1, n2, n3, nk, x, off, gran, gmap, lens, C, out, salt, R, lv, first, grp):
    """out[k] = P(k | stack x) for every kind, as chain.prob_all, but every kind that a
    shorter context drops keeps its vote (from distance `first` on)."""
    L = lens.shape[0]
    D = R.shape[0] + 1
    for k in range(C):
        out[k] = 1.0 / C
    seen = True
    near = x[1]
    g = grp[near] if 0 <= near < C else -1
    for lev in range(L):
        m = lens[lev]
        vote = False
        if m >= first and m <= D and g >= 0:
            f = x[off[lev, 0]]
            if 0 <= f < C:
                vote = True
        if vote:
            z = 0.0
            for k in range(C):
                lv[k] = out[k] * R[m - 2, f, g, k]
                z += lv[k]
            for k in range(C):
                lv[k] /= z
        else:
            for k in range(C):
                lv[k] = out[k]
        if seen:
            if m > 0:
                ckey = CH.view_key(lev, x, off, gran, gmap, m, salt)
                cslot = kn.find(keys, ckey)
                if keys[cslot] != ckey or tot[cslot] == 0:
                    seen = False
                else:
                    t = float(tot[cslot])
                    a1, a2, a3 = n1[cslot], n2[cslot], n3[cslot]
            else:
                ckey = np.uint64(lev + 1 + salt) * CH.M2
                t = float(nk[0, 0])
                if t == 0:
                    seen = False
                else:
                    a1, a2, a3 = nk[0, 1], nk[0, 2], nk[0, 3]
        if not seen:
            for k in range(C):
                out[k] = lv[k]
            continue
        d1, d2, d3 = kn._discounts(nk, lev + 1)
        gamma = d1 * a1 + d2 * a2 + d3 * a3
        for k in range(C):
            key = CH.with_kind(ckey, k)
            slot = kn.find(keys, key)
            c = cnt[slot] if keys[slot] == key else 0
            disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
            out[k] = (max(c - disc, 0.0) + gamma * lv[k]) / t


@njit(cache=True)
def prod_logs(keys, cnt, tot, n1, n2, n3, nk, X, off, gran, lens, nlev, gmap, C, ks, start, end, R, first, grp, out):
    acc = np.zeros(C)
    lv = np.zeros(C)
    for i in range(start, end):
        prob_all_prod(keys, cnt, tot, n1, n2, n3, nk[0], X[i], off[0], gran[0], gmap, lens[0, :nlev[0]], C, acc, 0, R, lv, first, grp)
        out[i - start] = np.log2(max(acc[ks[i]], 1e-300))


class Product:
    """A Fold model with folding off whose guess of the next kind backs off to a product."""

    def __init__(self, model, train, a=2.0, w=1.0, reach=4, first=2, cond=1, counts=None):
        """cond: what the far kind's vote is measured against. 0: nothing (plain pairs),
        1: the coarse group (of 64) of the kind just before, 2: its group of 16."""
        assert len(model.lam) == 1, "kinds only"
        self.m = model
        self.ids = model.ids
        self.first = first
        C = model.C
        self.grp = (model.gmap[cond, :C] if cond else np.zeros(C)).astype(np.int32)
        if counts is None:
            ks = model.kind[train].astype(np.int32)
            counts = np.zeros((reach - 1, C, int(self.grp.max()) + 1, C), dtype=np.float32)
            pair_counts(ks, model.stack(ks), C, reach, self.grp, 0, len(ks), counts)
        self.counts = counts
        self.R = ratios(counts, a, w)

    def kind_logs(self, sym):
        m = self.m
        sym = np.asarray(sym, dtype=np.int32)
        ks = m.kind[sym].astype(np.int32)
        out = np.empty(len(sym) - 1)
        prod_logs(*m.KT(), m.stack(ks), *m.VW(), m.C, ks, 1, len(sym), self.R, self.first, self.grp, out)
        return out

    def score_ids(self, sym, parts=None):
        if parts is None:
            parts = np.empty((len(sym) - 1, 2))
        self.m.score_ids(sym, parts)
        parts[:, 0] = self.kind_logs(sym)
        return parts.sum(1)

    def score_words(self, toks):
        return self.score_ids(self.ids(toks))
