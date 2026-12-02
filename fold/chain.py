"""One chain of views, from sharp to blurred, counted the Kneser-Ney way.

A view is a way of looking at the stack: which items, and how finely
(the kind itself, or one of 64 or 16 coarse kinds). The views are
ordered so that each is a blurred copy of the one before. The sharpest
view that has seen the context speaks first; what it has not seen it
hands down to the next view, with the same discounts and the same
"count the different contexts, not the sightings" rule as the n-gram
(interpolated modified Kneser-Ney). With views (4 3 2 1), (3 2 1),
(2 1), (1) at the finest grain this is exactly the 5-gram of kinds.
"""
import numpy as np
from numba import njit
import kn

M1 = kn.M1
M2 = kn.M2
S33 = kn.S33
ZERO = np.uint64(0)
ONE = np.uint64(1)


@njit(cache=True)
def view_key(lev, x, off, gran, gmap, m, salt):
    """Key of view `lev` of what the predictor is shown (x). `salt` keeps the chains that share
    one table apart."""
    h = np.uint64(lev + 1 + salt) * M2
    for s in range(m):
        h = (h ^ (np.uint64(gmap[gran[lev, s], x[off[lev, s]]]) + M1)) * M2
        h ^= h >> S33
    if h == ZERO:
        h = ONE
    return h


@njit(cache=True)
def with_kind(ckey, k):
    h = (ckey ^ (np.uint64(k) + M1 + M1)) * M2
    h ^= h >> S33
    if h == ZERO:
        h = ONE
    return h


@njit(cache=True)
def update(keys, cnt, tot, n1, n2, n3, nk, x, k, off, gran, gmap, lens, full, salt):
    """Count kind k after stack x. Views run from lev = L-1 (sharpest) down to 0 (lens[0] = 0).
    A view with full[lev] counts every sighting; the others count, the Kneser-Ney way, only
    the sightings that were new to the view above."""
    L = lens.shape[0]
    new_above = True
    for lev in range(L - 1, -1, -1):
        if not (new_above or full[lev]):
            new_above = False
            continue
        if lens[lev] > 0:
            ckey = view_key(lev, x, off, gran, gmap, lens[lev], salt)
            cslot = kn.find(keys, ckey)
            if keys[cslot] == ZERO:
                keys[cslot] = ckey
        else:
            ckey = np.uint64(lev + 1 + salt) * M2
            cslot = -1
        key = with_kind(ckey, k)
        slot = kn.find(keys, key)
        if keys[slot] == ZERO:
            keys[slot] = key
        c = kn._bump(cnt, tot, n1, n2, n3, nk, lev + 1, slot, cslot)
        new_above = c == 1


@njit(cache=True)
def prob(keys, cnt, tot, n1, n2, n3, nk, x, k, off, gran, gmap, lens, C, salt):
    """P(k | stack x)."""
    L = lens.shape[0]
    p = 1.0 / C
    for lev in range(L):
        if lens[lev] > 0:
            ckey = view_key(lev, x, off, gran, gmap, lens[lev], salt)
            cslot = kn.find(keys, ckey)
            if keys[cslot] != ckey or tot[cslot] == 0:
                break
            t = float(tot[cslot])
            a1, a2, a3 = n1[cslot], n2[cslot], n3[cslot]
        else:
            ckey = np.uint64(lev + 1 + salt) * M2
            t = float(nk[0, 0])
            if t == 0:
                break
            a1, a2, a3 = nk[0, 1], nk[0, 2], nk[0, 3]
        key = with_kind(ckey, k)
        slot = kn.find(keys, key)
        c = cnt[slot] if keys[slot] == key else 0
        d1, d2, d3 = kn._discounts(nk, lev + 1)
        disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
        gamma = d1 * a1 + d2 * a2 + d3 * a3
        p = (max(c - disc, 0.0) + gamma * p) / t
    return p


@njit(cache=True)
def count(keys, cnt, tot, n1, n2, n3, nk, ks, X, off, gran, gmap, lens, full, start, end):
    for i in range(start, end):
        update(keys, cnt, tot, n1, n2, n3, nk, X[i], ks[i], off, gran, gmap, lens, full, 0)


@njit(cache=True)
def probs(keys, cnt, tot, n1, n2, n3, nk, ks, X, off, gran, gmap, lens, C, start, end, out):
    for i in range(start, end):
        out[i - start] = prob(keys, cnt, tot, n1, n2, n3, nk, X[i], ks[i], off, gran, gmap, lens, C, 0)


def spec(views):
    """views: sharpest first, each (offsets, grains) or (offsets, grains, 'full'); the empty view
    is added at the end. 'full' = the view counts every sighting (see update)."""
    views = list(views) + [((), ())]
    L = len(views)
    lens = np.zeros(L, dtype=np.int32)
    off = np.zeros((L, 8), dtype=np.int32)
    gran = np.zeros((L, 8), dtype=np.int32)
    full = np.zeros(L, dtype=np.bool_)
    for i, v in enumerate(views):
        o, g = v[0], v[1]
        lev = L - 1 - i
        lens[lev] = len(o)
        off[lev, :len(o)] = o
        gran[lev, :len(o)] = g
        full[lev] = len(v) > 2 or i == 0
    return off, gran, lens, full


class Chain:
    def __init__(self, views, bits=26):
        self.off, self.gran, self.lens, self.full = spec(views)
        size = 1 << bits
        self.keys = np.zeros(size, dtype=np.uint64)
        self.cnt = np.zeros(size, dtype=np.int32)
        self.tot = np.zeros(size, dtype=np.int32)
        self.n1 = np.zeros(size, dtype=np.int32)
        self.n2 = np.zeros(size, dtype=np.int32)
        self.n3 = np.zeros(size, dtype=np.int32)
        self.nk = np.zeros((len(self.lens) + 1, 6), dtype=np.int64)

    def t(self):
        return (self.keys, self.cnt, self.tot, self.n1, self.n2, self.n3, self.nk)

    def count(self, ks, X, gmap, start, end):
        count(*self.t(), ks, X, self.off, self.gran, gmap, self.lens, self.full, start, end)

    def probs(self, ks, X, gmap, C, start, end):
        out = np.empty(end - start)
        probs(*self.t(), ks, X, self.off, self.gran, gmap, self.lens, C, start, end, out)
        return out


FINE = (((4, 3, 2, 1), (0, 0, 0, 0)), ((3, 2, 1), (0, 0, 0)), ((2, 1), (0, 0)), ((1,), (0,)))


@njit(cache=True)
def prob_all(keys, cnt, tot, n1, n2, n3, nk, x, off, gran, gmap, lens, C, out, salt):
    """out[k] = P(k | stack x) for every kind k at once."""
    L = lens.shape[0]
    for k in range(C):
        out[k] = 1.0 / C
    for lev in range(L):
        if lens[lev] > 0:
            ckey = view_key(lev, x, off, gran, gmap, lens[lev], salt)
            cslot = kn.find(keys, ckey)
            if keys[cslot] != ckey or tot[cslot] == 0:
                break
            t = float(tot[cslot])
            a1, a2, a3 = n1[cslot], n2[cslot], n3[cslot]
        else:
            ckey = np.uint64(lev + 1 + salt) * M2
            t = float(nk[0, 0])
            if t == 0:
                break
            a1, a2, a3 = nk[0, 1], nk[0, 2], nk[0, 3]
        d1, d2, d3 = kn._discounts(nk, lev + 1)
        gamma = d1 * a1 + d2 * a2 + d3 * a3
        for k in range(C):
            key = with_kind(ckey, k)
            slot = kn.find(keys, key)
            c = cnt[slot] if keys[slot] == key else 0
            disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
            out[k] = (max(c - disc, 0.0) + gamma * out[k]) / t


def suffix(off, gran):
    """The n-gram way of blurring: drop the farthest item, again and again."""
    return tuple((tuple(off[i:]), tuple(gran[i:])) for i in range(len(off)))


def stack_specs(chains):
    """Several chains as arrays: off[e, lev, s], gran[e, lev, s], lens[e, lev], full[e, lev], nlev[e]."""
    sp = [spec(c) for c in chains]
    E = len(sp)
    L = max(len(s[2]) for s in sp)
    off = np.zeros((E, L, 8), dtype=np.int32)
    gran = np.zeros((E, L, 8), dtype=np.int32)
    lens = np.zeros((E, L), dtype=np.int32)
    full = np.zeros((E, L), dtype=np.bool_)
    nlev = np.zeros(E, dtype=np.int32)
    for e, (o, g, ln, fu) in enumerate(sp):
        nlev[e] = len(ln)
        off[e, :len(ln)] = o
        gran[e, :len(ln)] = g
        lens[e, :len(ln)] = ln
        full[e, :len(ln)] = fu
    return off, gran, lens, full, nlev
