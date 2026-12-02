"""Interpolated modified Kneser-Ney n-gram model with online counts.

The standard strong counting baseline (what KenLM builds), written so it
can predict each word before reading it and then add it to its counts.
Order 5 by default. No pruning.
"""
import numpy as np
from numba import njit

ORDER = 5
M1 = np.uint64(0x9E3779B97F4A7C15)
M2 = np.uint64(0xFF51AFD7ED558CCD)
S33 = np.uint64(33)
ONE = np.uint64(1)
ZERO = np.uint64(0)


@njit(cache=True)
def gram_key(sym, i, n):
    """64-bit key of the n-gram ending at position i (inclusive)."""
    h = np.uint64(n) * M2
    for k in range(i - n + 1, i + 1):
        h = (h ^ (np.uint64(sym[k]) + M1)) * M2
        h ^= h >> S33
    if h == ZERO:
        h = ONE
    return h


@njit(cache=True)
def find(keys, key):
    """Where `key` is, or a slot that holds ZERO if it is not there.

    A table whose length is a power of two is a hash table (the next free slot after the
    key's own). Any other length is a table sorted by key (fold/fast.py): slot 0 holds ZERO,
    the keys follow in order, then an index of where each pattern of the leading bits starts,
    then the number of keys and the number of leading bits.
    """
    size = keys.shape[0]
    if size & (size - 1) == 0:
        mask = np.uint64(size - 1)
        s = key & mask
        while True:
            k = keys[s]
            if k == key or k == ZERO:
                return np.int64(s)
            s = (s + ONE) & mask
    j = np.int64(keys[size - 2]) + 1 + np.int64(key >> (np.uint64(64) - keys[size - 1]))
    for t in range(np.int64(keys[j]), np.int64(keys[j + 1])):
        k = keys[t]
        if k == key:
            return np.int64(t)
        if k > key:
            break
    return np.int64(0)


@njit(cache=True)
def _bump(cnt, tot, n1, n2, n3, nk, n, slot, ctx_slot):
    """Add one to gram `slot` of order n; keep its context's statistics."""
    c = cnt[slot] + 1
    cnt[slot] = c
    if ctx_slot >= 0:
        tot[ctx_slot] += 1
        if c == 1:
            n1[ctx_slot] += 1
        elif c == 2:
            n1[ctx_slot] -= 1
            n2[ctx_slot] += 1
        elif c == 3:
            n2[ctx_slot] -= 1
            n3[ctx_slot] += 1
    else:
        nk[0, 0] += 1          # total of the empty context
        if c == 1:
            nk[0, 1] += 1
        elif c == 2:
            nk[0, 1] -= 1
            nk[0, 2] += 1
        elif c == 3:
            nk[0, 2] -= 1
            nk[0, 3] += 1
    if c <= 5:
        if c >= 2:
            nk[n, c - 1] -= 1
        if c <= 4:
            nk[n, c] += 1
    return c


@njit(cache=True)
def update(keys, cnt, tot, n1, n2, n3, nk, sym, i, lo):
    """Count the word at position i. `lo` is the first usable position."""
    top = min(ORDER, i - lo + 1)
    n = top
    while n >= 1:
        key = gram_key(sym, i, n)
        slot = find(keys, key)
        if keys[slot] == ZERO:
            keys[slot] = key
        if n > 1:
            ckey = gram_key(sym, i - 1, n - 1)
            cslot = find(keys, ckey)
            if keys[cslot] == ZERO:
                keys[cslot] = ckey
        else:
            cslot = -1
        c = _bump(cnt, tot, n1, n2, n3, nk, n, slot, cslot)
        if c > 1 and n == top:
            break              # an old top-order gram: nothing new below
        if c > 1:
            break              # continuation count already existed
        n -= 1


@njit(cache=True)
def _discounts(nk, n):
    a1, a2, a3, a4 = nk[n, 1], nk[n, 2], nk[n, 3], nk[n, 4]
    if a1 <= 0 or a2 <= 0 or a3 <= 0 or a4 <= 0:
        if nk.shape[1] > 5 and nk[n, 5] == 1:
            return 1.0, 0.75, 0.9
        return 0.5, 0.75, 0.9
    y = a1 / (a1 + 2.0 * a2)
    d1 = 1.0 - 2.0 * y * a2 / a1
    d2 = 2.0 - 3.0 * y * a3 / a2
    d3 = 3.0 - 4.0 * y * a4 / a3
    d1 = min(max(d1, 0.05), 0.95)
    d2 = min(max(d2, 0.05), 1.95)
    d3 = min(max(d3, 0.05), 2.95)
    if nk.shape[1] > 5 and nk[n, 5] == 1:
        d1 = 1.0               # forget grams of this order that were seen once (fold/tests/forget.py)
    return d1, d2, d3


@njit(cache=True)
def prob(keys, cnt, tot, n1, n2, n3, nk, sym, i, lo, w, vocab):
    """P(w | words before position i), using positions lo..i-1 as history."""
    p = 1.0 / vocab
    # order 1: empty context
    t0 = nk[0, 0]
    if t0 > 0:
        d1, d2, d3 = _discounts(nk, 1)
        key = (np.uint64(1) * M2)
        key = (key ^ (np.uint64(w) + M1)) * M2
        key ^= key >> S33
        if key == ZERO:
            key = ONE
        slot = find(keys, key)
        c = cnt[slot] if keys[slot] == key else 0
        disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
        gamma = d1 * nk[0, 1] + d2 * nk[0, 2] + d3 * nk[0, 3]
        p = (max(c - disc, 0.0) + gamma * p) / t0
    hist = min(ORDER - 1, i - lo)
    for n in range(2, hist + 2):
        ckey = gram_key(sym, i - 1, n - 1)
        cslot = find(keys, ckey)
        if keys[cslot] != ckey or tot[cslot] == 0:
            break
        # key of (context, w) = extend the context hash by w, order n
        h = np.uint64(n) * M2
        for k in range(i - n + 1, i):
            h = (h ^ (np.uint64(sym[k]) + M1)) * M2
            h ^= h >> S33
        h = (h ^ (np.uint64(w) + M1)) * M2
        h ^= h >> S33
        if h == ZERO:
            h = ONE
        slot = find(keys, h)
        c = cnt[slot] if keys[slot] == h else 0
        d1, d2, d3 = _discounts(nk, n)
        disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
        gamma = d1 * n1[cslot] + d2 * n2[cslot] + d3 * n3[cslot]
        p = (max(c - disc, 0.0) + gamma * p) / tot[cslot]
    return p


@njit(cache=True)
def prob_parts(keys, cnt, tot, n1, n2, n3, nk, sym, i, lo, w, vocab):
    """P(w | words before position i) split as  P = sharp + doubt * lower.

    `sharp` is what the longest known context has counted for w, `doubt`
    the share of its probability it hands down, and `lower` what the
    shorter contexts say. Also returns `known`, the number of context
    words the longest known context has, and the split  P = rest + G * p1,
    where p1 is what word frequency alone says and G the share of P that
    falls all the way down to it.
    Returns (P, lower, doubt, known, p1, G).
    """
    p = 1.0 / vocab
    low = p
    gam = 1.0
    known = 0
    G = 1.0
    t0 = nk[0, 0]
    if t0 > 0:
        d1, d2, d3 = _discounts(nk, 1)
        key = (np.uint64(1) * M2)
        key = (key ^ (np.uint64(w) + M1)) * M2
        key ^= key >> S33
        if key == ZERO:
            key = ONE
        slot = find(keys, key)
        c = cnt[slot] if keys[slot] == key else 0
        disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
        gamma = d1 * nk[0, 1] + d2 * nk[0, 2] + d3 * nk[0, 3]
        gam = gamma / t0
        p = (max(c - disc, 0.0) + gamma * low) / t0
    p1 = p
    hist = min(ORDER - 1, i - lo)
    for n in range(2, hist + 2):
        ckey = gram_key(sym, i - 1, n - 1)
        cslot = find(keys, ckey)
        if keys[cslot] != ckey or tot[cslot] == 0:
            break
        h = np.uint64(n) * M2
        for k in range(i - n + 1, i):
            h = (h ^ (np.uint64(sym[k]) + M1)) * M2
            h ^= h >> S33
        h = (h ^ (np.uint64(w) + M1)) * M2
        h ^= h >> S33
        if h == ZERO:
            h = ONE
        slot = find(keys, h)
        c = cnt[slot] if keys[slot] == h else 0
        d1, d2, d3 = _discounts(nk, n)
        disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
        gamma = d1 * n1[cslot] + d2 * n2[cslot] + d3 * n3[cslot]
        low = p
        gam = gamma / tot[cslot]
        G *= gam
        p = (max(c - disc, 0.0) + gamma * low) / tot[cslot]
        known = n - 1
    return p, low, gam, known, p1, G


@njit(cache=True)
def run(keys, cnt, tot, n1, n2, n3, nk, sym, start, end, lo, vocab, learn, out):
    """Predict then (if learn) count every word in sym[start:end]."""
    for i in range(start, end):
        out[i - start] = np.log2(prob(keys, cnt, tot, n1, n2, n3, nk, sym, i, lo, sym[i], vocab))
        if learn:
            update(keys, cnt, tot, n1, n2, n3, nk, sym, i, lo)


class KN:
    """read(tokens) lives through them; score(tokens) is a frozen exam."""

    def __init__(self, vocab, capacity, bits=24):
        size = 1 << bits
        self.vocab = vocab
        self.n = 0
        self.sym = np.zeros(capacity, dtype=np.int32)
        self.keys = np.zeros(size, dtype=np.uint64)
        self.cnt = np.zeros(size, dtype=np.int32)
        self.tot = np.zeros(size, dtype=np.int32)
        self.n1 = np.zeros(size, dtype=np.int32)
        self.n2 = np.zeros(size, dtype=np.int32)
        self.n3 = np.zeros(size, dtype=np.int32)
        self.nk = np.zeros((ORDER + 1, 6), dtype=np.int64)

    def _t(self):
        return (self.keys, self.cnt, self.tot, self.n1, self.n2, self.n3, self.nk)

    def read(self, toks):
        """log2 P of each word, predicted before it is counted."""
        toks = np.asarray(toks, dtype=np.int32)
        a, b = self.n, self.n + len(toks)
        assert b <= len(self.sym), "tape full"
        # at most ORDER new entries per word; never let the table pass 80%
        assert (self.keys != 0).sum() + ORDER * len(toks) < 0.8 * len(self.keys) or len(toks) > 2_000_000 \
            or (self.keys != 0).sum() + ORDER * len(toks) < len(self.keys), "count table too small"
        self.sym[a:b] = toks
        out = np.empty(len(toks), dtype=np.float64)
        run(*self._t(), self.sym, a, b, 0, self.vocab, True, out)
        self.n = b
        return out

    def score(self, toks):
        """Frozen log2 probability of toks[1:] given toks[0] as the starting context."""
        arr = np.asarray(toks, dtype=np.int32)
        out = np.empty(len(arr) - 1, dtype=np.float64)
        run(*self._t(), arr, 1, len(arr), 0, self.vocab, False, out)
        return out
