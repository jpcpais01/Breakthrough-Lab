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
whatever stands between. Kinds further back than the counted contexts reach (beyond four)
only vote. Nothing is trained: one table of pairs per distance, counted once.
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
def depth_of(ks, i, is_end, D):
    """How many kinds before place i belong to its sentence (at most D)."""
    d = 0
    while d < D and i - d - 1 >= 0 and not is_end[ks[i - d - 1]]:
        d += 1
    return d


@njit(cache=True)
def voter(ks, j, is_end, lgrp, GL):
    """Who votes from place j: the kind there, or (GL > 0) the kind together with the coarse
    group of the word on its left (GL = that word starts the sentence)."""
    f = ks[j]
    if GL > 0:
        gl = GL if (j == 0 or is_end[ks[j - 1]]) else lgrp[ks[j - 1]]
        f = f * (GL + 1) + gl
    return f


@njit(cache=True)
def pair_counts(ks, D, grp, is_end, lgrp, GL, start, end, out):
    """out[d - 2, f, g, k] = how often kind k came with voter f at distance d (d = 2 .. D) and with
    a kind of coarse group g just before it, in the same sentence."""
    for i in range(start, end):
        dep = depth_of(ks, i, is_end, D)
        if dep < 2:
            continue
        g = grp[ks[i - 1]]
        for d in range(2, dep + 1):
            out[d - 2, voter(ks, i - d, is_end, lgrp, GL), g, ks[i]] += 1.0


def ratios(counts, a, w, w_far=None, top=4):
    """((seen + a) / (expected + a)) ** w for every distance (w_far beyond the reach of the
    counted contexts). Expected: as if, given the coarse group of the kind just before, the
    far kind made no difference."""
    R = np.empty(counts.shape, dtype=np.float32)
    for j in range(counts.shape[0]):
        c = counts[j]                                  # f, g, k
        fg = c.sum(2)                                  # f, g
        gk = c.sum(0)                                  # g, k
        g = np.maximum(gk.sum(1), 1.0)                 # g
        e = fg[:, :, None] * (gk / g[:, None])[None]
        R[j] = ((c + a) / (e + a)) ** (w if (j + 2 <= top or w_far is None) else w_far)
    return R


@njit(cache=True)
def prob_all_prod(keys, cnt, tot, n1, n2, n3, nk, x, off, gran, gmap, lens, C, out, salt, R, lv, first, grp, ks, i, is_end, lgrp, GL):
    """out[k] = P(k | stack x) for every kind, as chain.prob_all, but every kind that a
    shorter context drops keeps its vote (from distance `first` on)."""
    L = lens.shape[0]
    D = R.shape[0] + 1
    for k in range(C):
        out[k] = 1.0 / C
    seen = True
    dep = depth_of(ks, i, is_end, D)
    g = grp[ks[i - 1]] if dep >= 1 else -1
    for lev in range(L):
        m = lens[lev]
        vote = m >= first and m <= dep
        if vote:
            f = voter(ks, i - m, is_end, lgrp, GL)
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
    # the kinds beyond the reach of the counted contexts only vote
    for d in range(max(lens[L - 1] + 1, first), dep + 1):
        f = voter(ks, i - d, is_end, lgrp, GL)
        z = 0.0
        for k in range(C):
            out[k] *= R[d - 2, f, g, k]
            z += out[k]
        for k in range(C):
            out[k] /= z


@njit(cache=True)
def prod_logs(keys, cnt, tot, n1, n2, n3, nk, X, off, gran, lens, nlev, gmap, C, ks, start, end, R, first, grp, is_end, lgrp, GL, out):
    acc = np.zeros(C)
    lv = np.zeros(C)
    for i in range(start, end):
        prob_all_prod(keys, cnt, tot, n1, n2, n3, nk[0], X[i], off[0], gran[0], gmap, lens[0, :nlev[0]], C, acc, 0, R, lv, first, grp, ks, i, is_end, lgrp, GL)
        out[i - start] = np.log2(max(acc[ks[i]], 1e-300))


class Product:
    """A Fold model with folding off whose guess of the next kind backs off to a product."""

    def __init__(self, model, train, a=2.0, w=1.0, reach=4, first=2, cond=2, w_far=None, counts=None, left=0):
        """cond: what the far kind's vote is measured against. 0: nothing (plain pairs),
        1: the coarse group (of 64) of the kind just before, 2: its group of 16.
        reach beyond 4: kinds further back than the counted contexts only vote (power w_far).
        left: the voter is the far kind alone (0) or the far kind with the coarse group (of 16)
        of the word on its left (2), so that "know that" and "the bone that" vote apart."""
        assert len(model.lam) == 1, "kinds only"
        self.m = model
        self.ids = model.ids
        self.first = first
        C = model.C
        self.grp = (model.gmap[cond, :C] if cond else np.zeros(C)).astype(np.int32)
        self.lgrp = (model.gmap[left, :C] if left else np.zeros(C)).astype(np.int32)
        self.GL = int(self.lgrp.max()) + 1 if left else 0
        if counts is None:
            ks = model.kind[train].astype(np.int32)
            counts = np.zeros((reach - 1, C * (self.GL + 1), int(self.grp.max()) + 1, C), dtype=np.float32)
            pair_counts(ks, reach, self.grp, model.is_end, self.lgrp, self.GL, 0, len(ks), counts)
        self.counts = counts
        self.R = ratios(counts[:reach - 1], a, w, w_far)

    def kind_logs(self, sym):
        m = self.m
        sym = np.asarray(sym, dtype=np.int32)
        ks = m.kind[sym].astype(np.int32)
        out = np.empty(len(sym) - 1)
        prod_logs(*m.KT(), m.stack(ks), *m.VW(), m.C, ks, 1, len(sym), self.R, self.first, self.grp, m.is_end, self.lgrp, self.GL, out)
        return out

    def score_ids(self, sym, parts=None):
        if parts is None:
            parts = np.empty((len(sym) - 1, 2))
        self.m.score_ids(sym, parts)
        parts[:, 0] = self.kind_logs(sym)
        return parts.sum(1)

    def score_words(self, toks):
        return self.score_ids(self.ids(toks))
