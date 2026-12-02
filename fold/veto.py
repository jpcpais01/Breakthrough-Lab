"""A veto for what was expected and never came. The last exploration of the night (see DEVLOG.md).

When a count falls back on a shorter context, the usual rule (Kneser-Ney) hands every unseen
continuation its share of the shorter context's guess. But some of those continuations were
expected many times in this context and never came: after "these big", a singular noun.
Here an unseen kind k keeps its share only to the extent that its absence could be luck:

    expected  = (sightings of the context) * P(k | shorter context)
    share of k is multiplied by  max( exp(-kappa * (expected - spare)), floor )

and what the vetoed kinds lose goes to the others. Nothing else changes: same counts, same
tables, no training.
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
def prob_all_veto(keys, cnt, tot, n1, n2, n3, nk, x, off, gran, gmap, lens, C, out, salt, kappa, floor, spare, low, cb, lv):
    """out[k] = P(k | stack x) for every kind, as chain.prob_all, with the veto from level `low` up."""
    L = lens.shape[0]
    for k in range(C):
        out[k] = 1.0 / C
    for lev in range(L):
        if lens[lev] > 0:
            ckey = CH.view_key(lev, x, off, gran, gmap, lens[lev], salt)
            cslot = kn.find(keys, ckey)
            if keys[cslot] != ckey or tot[cslot] == 0:
                break
            t = float(tot[cslot])
            a1, a2, a3 = n1[cslot], n2[cslot], n3[cslot]
        else:
            ckey = np.uint64(lev + 1 + salt) * CH.M2
            t = float(nk[0, 0])
            if t == 0:
                break
            a1, a2, a3 = nk[0, 1], nk[0, 2], nk[0, 3]
        d1, d2, d3 = kn._discounts(nk, lev + 1)
        gamma = d1 * a1 + d2 * a2 + d3 * a3
        z = 0.0
        for k in range(C):
            key = CH.with_kind(ckey, k)
            slot = kn.find(keys, key)
            c = cnt[slot] if keys[slot] == key else 0
            cb[k] = c
            v = out[k]
            if c == 0 and lev >= low:
                over = t * out[k] - spare
                if over > 0:
                    f = np.exp(-kappa * over)
                    if f < floor:
                        f = floor
                    v = out[k] * f
            lv[k] = v
            z += v
        for k in range(C):
            c = cb[k]
            disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
            out[k] = (max(c - disc, 0.0) + gamma * lv[k] / z) / t


@njit(cache=True)
def veto_logs(keys, cnt, tot, n1, n2, n3, nk, X, off, gran, lens, nlev, gmap, C, ks, start, end, kappa, floor, spare, low, out):
    acc = np.zeros(C)
    cb = np.zeros(C, dtype=np.int64)
    lv = np.zeros(C)
    for i in range(start, end):
        prob_all_veto(keys, cnt, tot, n1, n2, n3, nk[0], X[i], off[0], gran[0], gmap, lens[0, :nlev[0]], C, acc, 0,
                      kappa, floor, spare, low, cb, lv)
        out[i - start] = np.log2(max(acc[ks[i]], 1e-300))


class Veto:
    """A Fold model with folding off whose guess of the next kind uses the veto."""

    def __init__(self, model, kappa=1.0, floor=0.02, spare=0.0, low=1):
        assert len(model.lam) == 1, "kinds only"
        self.m, self.kappa, self.floor, self.spare, self.low = model, kappa, floor, spare, low
        self.ids = model.ids

    def kind_logs(self, sym):
        m = self.m
        sym = np.asarray(sym, dtype=np.int32)
        ks = m.kind[sym].astype(np.int32)
        out = np.empty(len(sym) - 1)
        veto_logs(*m.KT(), m.stack(ks), *m.VW(), m.C, ks, 1, len(sym), self.kappa, self.floor, self.spare, self.low, out)
        return out

    def score_ids(self, sym, parts=None):
        if parts is None:
            parts = np.empty((len(sym) - 1, 2))
        self.m.score_ids(sym, parts)
        parts[:, 0] = self.kind_logs(sym)
        return parts.sum(1)

    def score_words(self, toks):
        return self.score_ids(self.ids(toks))
