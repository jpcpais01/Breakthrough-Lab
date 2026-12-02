"""Fold: kinds from company, folding of groups that act as one word,
and prediction by counting on the folded sentence.

    python fold.py --words 10000000 --tag v0 --fold 0      # kinds only
    python fold.py --words 10000000 --tag v1               # the full method
"""
import os
import sys
import json
import time
import argparse
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D                                  # noqa: E402  (also puts rhyme/ on the path)
import kn                                         # noqa: E402
import kinds as K                                 # noqa: E402
import probe as PR                                # noqa: E402
import rules as RL                                # noqa: E402
import chain as CH                                # noqa: E402

ORDER = kn.ORDER                                  # 5: four items of context
ZERO = np.uint64(0)
ONE = np.uint64(1)
M1 = kn.M1
M2 = kn.M2
S33 = kn.S33


@njit(cache=True)
def prob_floor(keys, cnt, tot, n1, n2, n3, nk, sym, i, lo, w, floor):
    """Kneser-Ney P(w | words before i) whose lowest level is `floor` instead of word frequency.

    Where the exact words before i have been seen, their counts decide.
    Whatever probability they hand down ends at `floor`, which is what
    the kinds say.
    """
    p = floor
    hist = min(ORDER - 1, i - lo)
    for n in range(2, hist + 2):
        ckey = kn.gram_key(sym, i - 1, n - 1)
        cslot = kn.find(keys, ckey)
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
        slot = kn.find(keys, h)
        c = cnt[slot] if keys[slot] == h else 0
        d1, d2, d3 = kn._discounts(nk, n)
        disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
        gamma = d1 * n1[cslot] + d2 * n2[cslot] + d3 * n3[cslot]
        p = (max(c - disc, 0.0) + gamma * p) / tot[cslot]
    return p


@njit(cache=True)
def mix(ckey, k):
    h = (ckey ^ (np.uint64(k) + M1)) * M2
    h ^= h >> S33
    if h == ZERO:
        h = ONE
    return h


@njit(cache=True)
def count_words(keys, cnt, tot, n1, n2, n3, nk, gkeys, gsum, g1, g2, g3, usum, sym, kind, start, end):
    """Count every word after the words before it (Kneser-Ney, as in kn.update), and next to
    each count keep the same count summed over the words of one kind."""
    for i in range(start, end):
        top = min(ORDER, i + 1)
        n = top
        k = kind[sym[i]]
        while n >= 1:
            key = kn.gram_key(sym, i, n)
            slot = kn.find(keys, key)
            if keys[slot] == ZERO:
                keys[slot] = key
            if n > 1:
                ckey = kn.gram_key(sym, i - 1, n - 1)
                cslot = kn.find(keys, ckey)
                if keys[cslot] == ZERO:
                    keys[cslot] = ckey
            else:
                ckey = ZERO
                cslot = -1
            c = kn._bump(cnt, tot, n1, n2, n3, nk, n, slot, cslot)
            if n > 1:
                gk = mix(ckey, k)
                gs = kn.find(gkeys, gk)
                if gkeys[gs] == ZERO:
                    gkeys[gs] = gk
                gsum[gs] += 1
                if c == 1:
                    g1[gs] += 1
                elif c == 2:
                    g1[gs] -= 1
                    g2[gs] += 1
                elif c == 3:
                    g2[gs] -= 1
                    g3[gs] += 1
            else:
                usum[k, 0] += 1
                if c == 1:
                    usum[k, 1] += 1
                elif c == 2:
                    usum[k, 1] -= 1
                    usum[k, 2] += 1
                elif c == 3:
                    usum[k, 2] -= 1
                    usum[k, 3] += 1
            if c > 1:
                break
            n -= 1


@njit(cache=True)
def kind_mass(keys, cnt, tot, n1, n2, n3, nk, gkeys, gsum, g1, g2, g3, usum, sym, i, lo, k, base):
    """What the exact-word counter gives to all words of kind k together, after the words before i.

    Equal to the sum of kn.prob over the words of kind k. `base` is the
    share of spellings that are of kind k.
    """
    p = base
    t0 = nk[0, 0]
    if t0 > 0:
        d1, d2, d3 = kn._discounts(nk, 1)
        gamma = d1 * nk[0, 1] + d2 * nk[0, 2] + d3 * nk[0, 3]
        p = (usum[k, 0] - d1 * usum[k, 1] - d2 * usum[k, 2] - d3 * usum[k, 3] + gamma * p) / t0
    hist = min(ORDER - 1, i - lo)
    for n in range(2, hist + 2):
        ckey = kn.gram_key(sym, i - 1, n - 1)
        cslot = kn.find(keys, ckey)
        if keys[cslot] != ckey or tot[cslot] == 0:
            break
        gk = mix(ckey, k)
        gs = kn.find(gkeys, gk)
        d1, d2, d3 = kn._discounts(nk, n)
        num = 0.0
        if gkeys[gs] == gk:
            num = gsum[gs] - d1 * g1[gs] - d2 * g2[gs] - d3 * g3[gs]
        gamma = d1 * n1[cslot] + d2 * n2[cslot] + d3 * n3[cslot]
        p = (num + gamma * p) / tot[cslot]
    return p


XMAX = RL.XMAX                                    # top items of the stack a witness may look at
HY = RL.HY                                        # see rules.show for what the predictor is shown
RW = RL.RW
SH = RL.SH
SP = RL.SP
SALT = 32                                         # the chains share one table; chain e uses level ids from e * SALT


@njit(cache=True)
def count_kinds(keys, cnt, tot, n1, n2, n3, nk, ks, X, off, gran, lens, nlev, gmap, full, start, end):
    """Every witness (a chain of views) counts which kind followed. X[i] = what the predictor
    is shown before word i (rules.show)."""
    E = off.shape[0]
    for i in range(start, end):
        for e in range(E):
            CH.update(keys, cnt, tot, n1, n2, n3, nk[e], X[i], ks[i], off[e], gran[e], gmap,
                      lens[e, :nlev[e]], full[e, :nlev[e]], e * SALT)


@njit(cache=True)
def count_one(keys, cnt, tot, n1, n2, n3, nk, ks, X, off, gran, lens, nlev, gmap, full, e, start, end):
    """Witness e alone counts which kind followed."""
    for i in range(start, end):
        CH.update(keys, cnt, tot, n1, n2, n3, nk[e], X[i], ks[i], off[e], gran[e], gmap,
                  lens[e, :nlev[e]], full[e, :nlev[e]], e * SALT)


@njit(cache=True)
def gains(keys, cnt, tot, n1, n2, n3, nk, ks, X, off, gran, lens, nlev, gmap, lam, C, start, end, step, out):
    """out[j] = log2 P(kind | both readings) - log2 P(kind | plain reading) at word start + j * step;
    zero where the two readings show the same items."""
    one = np.zeros(C)
    acc = np.zeros(C)
    j = 0
    for i in range(start, end, step):
        if X[i, SP] >= 4:
            out[j] = 0.0
        else:
            k = ks[i]
            combine(keys, cnt, tot, n1, n2, n3, nk, X[i], off, gran, lens, nlev, gmap, lam, C, one, acc, 1)
            p0 = CH.prob(keys, cnt, tot, n1, n2, n3, nk[0], X[i], k, off[0], gran[0], gmap, lens[0, :nlev[0]], C, 0)
            out[j] = np.log2(acc[k]) - np.log2(p0)
        j += 1


@njit(cache=True)
def kind_probs(keys, cnt, tot, n1, n2, n3, nk, ks, X, off, gran, lens, nlev, gmap, C, start, end, out):
    """out[i - start, e] = P(kind of word i | witness e)."""
    E = off.shape[0]
    for i in range(start, end):
        for e in range(E):
            out[i - start, e] = CH.prob(keys, cnt, tot, n1, n2, n3, nk[e], X[i], ks[i], off[e], gran[e], gmap,
                                        lens[e, :nlev[e]], C, e * SALT)


@njit(cache=True)
def combine(keys, cnt, tot, n1, n2, n3, nk, x, off, gran, lens, nlev, gmap, lam, C, one, acc, mode):
    """acc[k] = P(k | everything shown), for every kind k.

    mode 1: the witnesses' guesses multiplied, each to its power lam[e], and scaled to sum to one.
    mode 5 (the model): the same for two witnesses, the plain words and the folded stack, used
    only where the two readings show different items (kind_prob); elsewhere the plain reading
    speaks alone.
    mode 2: two readings of the sentence. Witness 0 reads the plain words, witness 1 the folded
    stack. Where they read the same items they are one witness. Where they part, their guesses
    multiply, divided by the guess from the part they share (witness 2 + m, which reads only the
    m nearest words; m = 0: nothing), so that nothing is counted twice:
        P(k)  ~  plain(k) * (folded(k) / shared(k)) ** lam[1]
    """
    E = off.shape[0]
    if mode == 2 or mode == 3:
        # mode 2: the folded reading is the stack itself; mode 3: the stack beside the last word,
        # seen coarsely (it speaks only where it differs from the plain words within its reach)
        m = x[SP] if mode == 2 else x[SH]
        CH.prob_all(keys, cnt, tot, n1, n2, n3, nk[0], x, off[0], gran[0], gmap, lens[0, :nlev[0]], C, one, 0)
        for k in range(C):
            acc[k] = np.log(one[k])
        if m < (4 if mode == 2 else 3) and E >= 5:
            CH.prob_all(keys, cnt, tot, n1, n2, n3, nk[1], x, off[1], gran[1], gmap, lens[1, :nlev[1]], C, one, SALT)
            for k in range(C):
                acc[k] += lam[1] * np.log(one[k])
            e = 2 + m
            CH.prob_all(keys, cnt, tot, n1, n2, n3, nk[e], x, off[e], gran[e], gmap, lens[e, :nlev[e]], C, one, e * SALT)
            for k in range(C):
                acc[k] -= lam[1] * np.log(one[k])
    elif mode == 6:
        # the least convinced reading speaks: P(k) ~ min over the readings
        for k in range(C):
            acc[k] = 0.0
        for e in range(E):
            CH.prob_all(keys, cnt, tot, n1, n2, n3, nk[e], x, off[e], gran[e], gmap, lens[e, :nlev[e]], C, one, e * SALT)
            for k in range(C):
                acc[k] = min(acc[k], np.log(one[k]))
    else:
        for k in range(C):
            acc[k] = 0.0
        for e in range(E):
            if lam[e] == 0.0:
                continue
            CH.prob_all(keys, cnt, tot, n1, n2, n3, nk[e], x, off[e], gran[e], gmap, lens[e, :nlev[e]], C, one, e * SALT)
            for k in range(C):
                acc[k] += lam[e] * np.log(one[k])
    top = acc[0]
    for k in range(1, C):
        if acc[k] > top:
            top = acc[k]
    z = 0.0
    for k in range(C):
        acc[k] = np.exp(acc[k] - top)
        z += acc[k]
    for k in range(C):
        acc[k] /= z


@njit(cache=True)
def kind_prob(keys, cnt, tot, n1, n2, n3, nk, x, k, off, gran, lens, nlev, gmap, lam, C, one, acc, mode):
    """P(kind k | everything shown). mode 0: the witnesses' guesses averaged with shares lam."""
    E = off.shape[0]
    if mode == 0:
        pk = 0.0
        for e in range(E):
            if lam[e] > 0.0:
                pk += lam[e] * CH.prob(keys, cnt, tot, n1, n2, n3, nk[e], x, k, off[e], gran[e], gmap, lens[e, :nlev[e]], C, e * SALT)
        return pk
    if mode == 4:
        # averaged, with shares that depend on how much the two readings share here:
        # lam[m * E + e] for witness e where the readings share m items (m = 0..4)
        m = min(x[SP], 4)
        if m == 4:
            return CH.prob(keys, cnt, tot, n1, n2, n3, nk[0], x, k, off[0], gran[0], gmap, lens[0, :nlev[0]], C, 0)
        pk = 0.0
        for e in range(E):
            w = lam[m * E + e]
            if w > 0.0:
                pk += w * CH.prob(keys, cnt, tot, n1, n2, n3, nk[e], x, k, off[e], gran[e], gmap, lens[e, :nlev[e]], C, e * SALT)
        return pk
    if (mode == 2 and (x[SP] >= 4 or E < 5)) or (mode == 3 and (x[SH] >= 3 or E < 5)) or ((mode == 5 or mode == 6) and (x[SP] >= 4 or E < 2)):
        return CH.prob(keys, cnt, tot, n1, n2, n3, nk[0], x, k, off[0], gran[0], gmap, lens[0, :nlev[0]], C, 0)
    combine(keys, cnt, tot, n1, n2, n3, nk, x, off, gran, lens, nlev, gmap, lam, C, one, acc, mode)
    return acc[k]


@njit(cache=True)
def kind_dist(keys, cnt, tot, n1, n2, n3, nk, x, off, gran, lens, nlev, gmap, lam, C, one, acc, mode):
    """acc[k] = P(kind k | the kinds before, read plainly and folded), for every kind (modes 1 and 5)."""
    if off.shape[0] < 2 or ((mode == 5 or mode == 6) and x[SP] >= 4):
        CH.prob_all(keys, cnt, tot, n1, n2, n3, nk[0], x, off[0], gran[0], gmap, lens[0, :nlev[0]], C, acc, 0)
    else:
        combine(keys, cnt, tot, n1, n2, n3, nk, x, off, gran, lens, nlev, gmap, lam, C, one, acc, 6 if mode == 6 else 1)


@njit(cache=True)
def kind_logs(keys, cnt, tot, n1, n2, n3, nk, ks, X, off, gran, lens, nlev, gmap, lam, C, mode, start, end, step, out):
    """out[j] = log2 P(kind of word start + j * step | everything shown)."""
    one = np.zeros(C)
    acc = np.zeros(C)
    j = 0
    for i in range(start, end, step):
        out[j] = np.log2(kind_prob(keys, cnt, tot, n1, n2, n3, nk, X[i], ks[i], off, gran, lens, nlev, gmap, lam, C, one, acc, mode))
        j += 1


@njit(cache=True)
def score(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum,
          keys, cnt, tot, n1, n2, n3, nk, X, off, gran, lens, nlev, gmap, lam,
          sym, ks, V, tshare, C, start, end, lo, out, parts, mode, wv, loud):
    """log2 P of sym[start:end], each given the words from lo on.

    The witnesses say which kind comes next; the exact words before only say which word of
    that kind. parts[:, 0] = log2 P(kind), parts[:, 1] = log2 P(word | kind).
    """
    one = np.zeros(C)
    acc = np.zeros(C)
    for i in range(start, end):
        w = sym[i]
        k = ks[i]
        pw = kn.prob(wk, wc, wt, w1, w2, w3, wnk, sym, i, lo, w, V)
        pm = kind_mass(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum, sym, i, lo, k, tshare[k])
        if wv > 0.0:
            # the exact words also say which kind comes next; their guess and the kinds' guess multiply
            kind_dist(keys, cnt, tot, n1, n2, n3, nk, X[i], off, gran, lens, nlev, gmap, lam, C, one, acc, mode)
            z = 0.0
            pk = 0.0
            for k2 in range(C):
                m = kind_mass(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum, sym, i, lo, k2, tshare[k2])
                q = acc[k2] ** (1.0 - wv) * max(m, 1e-300) ** wv
                z += q
                if k2 == k:
                    pk = q
            pk /= z
        elif loud != 1.0:
            # the kinds speak louder than the words: their guess is raised to the power `loud`
            kind_dist(keys, cnt, tot, n1, n2, n3, nk, X[i], off, gran, lens, nlev, gmap, lam, C, one, acc, mode)
            z = 0.0
            for k2 in range(C):
                z += acc[k2] ** loud
            pk = acc[k] ** loud / z
        else:
            pk = kind_prob(keys, cnt, tot, n1, n2, n3, nk, X[i], k, off, gran, lens, nlev, gmap, lam, C, one, acc, mode)
        within = min(1.0, pw / pm)
        parts[i - start, 0] = np.log2(pk)
        parts[i - start, 1] = np.log2(within)
        out[i - start] = np.log2(pk * within)


class Tables:
    def __init__(self, bits):
        size = 1 << bits
        self.keys = np.zeros(size, dtype=np.uint64)
        self.cnt = np.zeros(size, dtype=np.int32)
        self.tot = np.zeros(size, dtype=np.int32)
        self.n1 = np.zeros(size, dtype=np.int32)
        self.n2 = np.zeros(size, dtype=np.int32)
        self.n3 = np.zeros(size, dtype=np.int32)
        self.nk = np.zeros((ORDER + 1, 6), dtype=np.int64)

    def t(self):
        return (self.keys, self.cnt, self.tot, self.n1, self.n2, self.n3, self.nk)

    def fill(self):
        return float((self.keys != 0).mean())


# A witness is a chain of views of what the predictor is shown, sharpest first (see chain.py and
# rules.show). In a view an item is named by its place and its grain: 0 = the kind itself,
# 1 = one of 64 coarse kinds, 2 = one of 16.
READINGS = (
    CH.suffix((RW + 4, RW + 3, RW + 2, RW + 1), (0, 0, 0, 0)),   # the plain reading: the last four words
    CH.suffix((4, 3, 2, 1), (0, 0, 0, 0)),                       # the folded reading: the top four items of the stack
    (),                                                          # what the two may share: nothing,
    CH.suffix((RW + 1,), (0,)),                                  # the last word,
    CH.suffix((RW + 2, RW + 1), (0, 0)),                         # the last two,
    CH.suffix((RW + 3, RW + 2, RW + 1), (0, 0, 0)),              # the last three
)
COARSE = (
    CH.suffix((RW + 4, RW + 3, RW + 2, RW + 1), (0, 0, 0, 0)),   # the plain reading
    CH.suffix((HY + 2, HY + 1, 0), (1, 1, 1)),                   # the folded reading, coarsely: the last word and two items beside it
    (),
    CH.suffix((RW + 1,), (1,)),                                  # what they may share, as coarsely: the last word,
    CH.suffix((RW + 2, RW + 1), (1, 1)),                         # the last two
)
HEADS = (
    CH.suffix((RW + 4, RW + 3, RW + 2, RW + 1), (0, 0, 0, 0)),   # the plain reading
    CH.suffix((HY + 2, HY + 1, 0), (2, 0, 2)),                   # the folded reading: the item beside the last word, the last word coarsely
    (),
    CH.suffix((RW + 1,), (2,)),                                  # what they may share: the last word, as coarsely,
    CH.suffix((RW + 2, RW + 1), (0, 2)),                         # and the word before it
)
PLAIN = READINGS[:1]


def depth_reading(l):
    """The top four items of the stack folded to depth l (several depths are shown side by side)."""
    b = l * RL.WIDTH
    return CH.suffix((b + 4, b + 3, b + 2, b + 1), (0, 0, 0, 0))


TWO = READINGS[:2]                                               # the plain reading and the folded stack, averaged
WITNESSES = (                                                    # the older set, on the folded stack alone
    CH.suffix((4, 3, 2, 1), (0, 0, 0, 0)),
    CH.suffix((4, 3, 2, 1), (1, 1, 1, 0)),
    CH.suffix((5, 4, 3, 2), (1, 1, 1, 0)),
    CH.suffix((4, 3, 2, 1), (2, 2, 2, 2)),
)


class Fold:
    def __init__(self, train, words, C=400, rules=None, log=print, witnesses=None, bits_k=26, mode=5, trust=0.5, search=None, kind=None):
        """rules: None = no folding; an array = the rule table T[A, B] -> Z (or -1); 'learn' = earn them now."""
        t0 = time.time()
        self.log = log
        self.words = list(words)
        self.wid = {w: i for i, w in enumerate(self.words)}
        self.counts = np.bincount(train, minlength=len(words)).astype(np.float64)
        n = len(train)
        cache = os.path.join(D.DATA, "kinds_%d_%d.npy" % (n, C))
        self.kinfo = {}
        if kind is not None:                       # kinds made elsewhere (tests/lenses.py): one per spelling
            kind = np.asarray(kind)
        elif os.path.exists(cache):
            kind = np.load(cache)
        else:
            kind, _, self.kinfo = K.learn(train, words, C=C, log=log)
            np.save(cache, kind)
        known = np.nonzero(self.counts >= 10)[0]
        self.C = int(kind.max()) + 1
        self.endings = K.Endings([words[i] for i in known], kind[known], self.counts[known], self.C)
        self.kind = kind.astype(np.int32)
        ks = self.kind[train]
        # items on the stack: a kind (0..C-1), or a kind with a mark (C..2C-1: a head that has taken
        # something in); none = 2C. Coarse grains: 64 and 16 groups of kinds, marked items apart.
        self.NI = 2 * self.C
        self.none = self.NI
        self.gmap = np.zeros((3, self.NI + 1), dtype=np.int32)
        self.gmap[0] = np.arange(self.NI + 1)
        for g, S in ((1, 64), (2, 16)):
            cpath = os.path.join(D.DATA, "coarse_%d_%d_%d.npy" % (n, C, S))
            if os.path.exists(cpath):
                grp = np.load(cpath)
            else:
                grp = K.coarsen(ks, self.C, S)
                np.save(cpath, grp)
            self.gmap[g, :self.C] = grp
            self.gmap[g, self.C:self.NI] = grp + S
            self.gmap[g, self.NI] = 2 * S
        self.is_end = np.zeros(self.NI + 1, dtype=np.bool_)
        for w in (".", "?", "!"):
            self.is_end[self.kind[self.wid[w]]] = True
        self.t_kinds = time.time() - t0
        # folding rules
        self.Ts = None
        self.can = None                            # which word can join which item (rules.can_join), when pairs wait
        if rules is None:
            self.T = np.full((self.NI, self.NI), -1, dtype=np.int32)
        elif isinstance(rules, (list, tuple)):
            # several depths of folding, each a reading of its own (shallow first)
            self.Ts = []
            for r in rules:
                T = np.full((self.NI, self.NI), -1, dtype=np.int32)
                r = np.asarray(r, dtype=np.int32)
                T[:r.shape[0], :r.shape[1]] = r
                self.Ts.append(T)
            self.T = self.Ts[-1]
        elif isinstance(rules, str):
            import search as S                              # here, because search.py uses this file
            self.T, self.rule_gain, self.rule_use, self.rule_info = S.learn_company(
                ks.astype(np.int32), self.is_end, self.C, self.gmap, trust=trust, log=log, **(search or {}))
        else:
            self.T = np.full((self.NI, self.NI), -1, dtype=np.int32)
            r = np.asarray(rules, dtype=np.int32)
            self.T[:r.shape[0], :r.shape[1]] = r
        self.t_rules = time.time() - t0 - self.t_kinds
        # exact words
        bits = max(18, int(np.ceil(np.log2(4.2 * n))))
        bits = min(bits, int(os.environ.get("FOLD_BITS_CAP", "99")))     # a 15 GB machine holds 27 bits; 44M words fill that to about three quarters
        self.W = Tables(bits)
        size = 1 << bits
        self.gkeys = np.zeros(size, dtype=np.uint64)
        self.gsum = np.zeros(size, dtype=np.int32)
        self.g1 = np.zeros(size, dtype=np.int32)
        self.g2 = np.zeros(size, dtype=np.int32)
        self.g3 = np.zeros(size, dtype=np.int32)
        self.usum = np.zeros((self.C, 4), dtype=np.int64)
        self.V = len(words)
        self.tshare = np.bincount(self.kind, minlength=self.C) / float(self.V)
        count_words(*self.W.t(), *self.G(), train, self.kind, 0, n)
        # witnesses. mode 0: averaged; 1: multiplied; 2: two readings (see combine)
        self.mode = mode
        self.words_say = 0.0                       # power of the exact words' guess of the next kind
        self.loud = 1.0                            # power of the kinds' guess (1 = a plain probability)
        if witnesses is None:
            witnesses = PLAIN if rules is None else TWO
            if self.Ts is not None:
                witnesses = READINGS[:1] + tuple(depth_reading(l) for l in range(len(self.Ts)))
                self.mode = 1
        # the kinds' own table: about 1.7 entries per word at 30M words with 400 kinds, so it grows with the text
        bits_k = max(bits_k, int(np.ceil(np.log2(2.6 * n))))
        self.set_witnesses(witnesses, ks, min(bits_k, bits) + (1 if len(witnesses) > 2 else 0))
        if mode == 5 and len(witnesses) == 2:
            self.lam = np.array([1.0 - trust, trust])
        if mode in (2, 3):
            self.lam = np.ones(len(witnesses))
        self.seconds = time.time() - t0
        log("  counted: word table %.0f%% full, %d witnesses, %.0f s in all" % (100 * self.W.fill(), len(witnesses), self.seconds))

    def set_witnesses(self, witnesses, ks, bits_k, upto=None):
        E = len(witnesses)
        self.off, self.gran, self.lens, self.full, self.nlev = CH.stack_specs(witnesses)
        self.K = Tables(bits_k)
        self.knk = np.zeros((E, self.lens.shape[1] + 1, 6), dtype=np.int64)
        self.lam = np.full(E, 1.0 / E)
        ks = np.asarray(ks, dtype=np.int32)
        count_kinds(*self.KT(), ks, self.stack(ks), *self.VW(), self.full, 0, len(ks) if upto is None else upto)
        assert self.K.fill() < 0.85, "kind table too full: %.2f" % self.K.fill()

    def KT(self):
        return (self.K.keys, self.K.cnt, self.K.tot, self.K.n1, self.K.n2, self.K.n3, self.knk)

    def VW(self):
        return (self.off, self.gran, self.lens, self.nlev, self.gmap)

    def stack(self, ks):
        """X[i, j] = the item j from the top of the folded stack just before word i."""
        ks = np.asarray(ks, dtype=np.int32)
        if self.Ts is None:
            X = np.zeros((len(ks), RL.WIDTH), dtype=np.int16)
            if RL.WAIT and self.can is None:
                self.can = RL.can_join(self.T)
            RL.tops(ks, self.T, self.is_end, self.none, X, can=self.can)
            return X
        X = np.zeros((len(ks), RL.WIDTH * len(self.Ts)), dtype=np.int16)
        one = np.zeros((len(ks), RL.WIDTH), dtype=np.int16)
        for l, T in enumerate(self.Ts):
            RL.tops(ks, T, self.is_end, self.none, one)
            X[:, l * RL.WIDTH:(l + 1) * RL.WIDTH] = one
        return X

    def G(self):
        return (self.gkeys, self.gsum, self.g1, self.g2, self.g3, self.usum)

    # ---- words the text never showed
    def ids(self, toks):
        out = np.empty(len(toks), dtype=np.int32)
        for j, w in enumerate(toks):
            i = self.wid.get(w)
            if i is None:
                i = len(self.words)
                self.words.append(w)
                self.wid[w] = i
                k = int(np.argmax(self.endings.logp(w)))
                self.kind = np.append(self.kind, np.int32(k))
                self.counts = np.append(self.counts, 0.0)
            out[j] = i
        return out

    def witness_probs(self, sym):
        """P(kind of each word after the first | each witness)."""
        sym = np.asarray(sym, dtype=np.int32)
        ks = self.kind[sym].astype(np.int32)
        out = np.empty((len(sym) - 1, len(self.lam)))
        kind_probs(*self.KT(), ks, self.stack(ks), *self.VW(), self.C, 1, len(sym), out)
        return out

    def kind_logs(self, sym, step=1):
        """log2 P(kind of each word after the first | everything shown), every step-th word."""
        sym = np.asarray(sym, dtype=np.int32)
        ks = self.kind[sym].astype(np.int32)
        out = np.empty(len(range(1, len(sym), step)))
        kind_logs(*self.KT(), ks, self.stack(ks), *self.VW(), self.lam, self.C, self.mode, 1, len(sym), step, out)
        return out

    def score_ids(self, sym, parts=None):
        sym = np.asarray(sym, dtype=np.int32)
        ks = self.kind[sym].astype(np.int32)
        out = np.empty(len(sym) - 1)
        if parts is None:
            parts = np.empty((len(sym) - 1, 2))
        score(*self.W.t(), *self.G(), *self.KT(), self.stack(ks), *self.VW(), self.lam,
              sym, ks, self.V, self.tshare, self.C, 1, len(sym), 0, out, parts, self.mode, self.words_say, self.loud)
        return out

    def score_words(self, toks):
        """log2 P of toks[1:] given toks[0]."""
        return self.score_ids(self.ids(toks))


def tune_shares(P, rounds=200):
    """Shares of the witnesses that make the held-out kinds most probable (EM: each
    share becomes the average credit its witness earned)."""
    E = P.shape[1]
    lam = np.full(E, 1.0 / E)
    for _ in range(rounds):
        r = P * lam
        r /= r.sum(1, keepdims=True)
        lam = r.mean(0)
    return lam, float(-np.log2((P * lam).sum(1)).mean())


# ---------------------------------------------------------------- exams

def blimp(model, half, names=None):
    res = {}
    for name, pairs in D.blimp_pairs(half).items():
        if names is not None and name not in names:
            continue
        ok = 0
        for good, bad in pairs:
            ok += model.score_words(["."] + good).sum() > model.score_words(["."] + bad).sum()
        res[name] = ok / len(pairs)
    res["MEAN"] = float(np.mean(list(res.values())))
    return res


def held_bits(model, held, chunk=50_000):
    tot, n = 0.0, 0
    for s in range(0, len(held) - 1, chunk):
        seg = held[max(0, s - 64):s + chunk + 1]
        lp = model.score_ids(seg)
        skip = len(seg) - 1 - min(chunk, len(held) - 1 - s)
        tot -= lp[skip:].sum()
        n += len(lp) - skip
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=None, help="train on the first N words (default: all but the held-out tail)")
    ap.add_argument("--C", type=int, default=400, help="number of kinds")
    ap.add_argument("--fold", default="learn", help="'learn', 'off', or a saved rule table (.npy)")
    ap.add_argument("--trust", type=float, default=0.5, help="weight of the folded reading where the two readings differ")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--minpair", type=int, default=100)
    ap.add_argument("--half", default="dev", choices=("dev", "test", "both", "none"))
    ap.add_argument("--tag", default="v0")
    a = ap.parse_args()
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts, a.words)
    t0 = time.time()
    rules = None if a.fold == "off" else ("learn" if a.fold == "learn" else np.load(a.fold))
    model = Fold(train, words, C=a.C, rules=rules, trust=a.trust, search={"rounds": a.rounds, "minpair": a.minpair})
    name = "fold_%s_%dk" % (a.tag, len(train) // 1000)
    if a.fold == "learn":
        np.save(os.path.join(D.DATA, "rules_%s.npy" % name), model.T)
    res = {"tag": a.tag, "words": int(len(train)), "C": model.C, "fold": a.fold, "trust": a.trust,
           "learn_seconds": time.time() - t0, "seconds_kinds": model.t_kinds, "seconds_rules": model.t_rules,
           "kinds": model.kinfo, "rules": int((model.T >= 0).sum())}
    res["kind_bits"] = float(-model.kind_logs(held).mean())
    res["held_bits_per_word"] = held_bits(model, held)
    try:
        res["probe"] = PR.run(model, train, words)
        print(PR.line(res["probe"]), flush=True)
    except ValueError:                             # too little text for the probe's noun lists
        res["probe"] = None
    print("held-out text: %.3f bits per word (%.3f to name the kind) | %d folding rules | learned in %.0f s" % (
        res["held_bits_per_word"], res["kind_bits"], res["rules"], res["learn_seconds"]), flush=True)
    for half in {"dev": ("dev",), "test": ("test",), "both": ("dev", "test"), "none": ()}[a.half]:
        t1 = time.time()
        res["blimp_" + half] = blimp(model, half)
        print("BLiMP %s mean %.4f (%.0f s)" % (half, res["blimp_" + half]["MEAN"], time.time() - t1), flush=True)
    json.dump(res, open(os.path.join(HERE, "runs", name + ".json"), "w"), indent=1)
    print("saved runs/%s.json" % name)


if __name__ == "__main__":
    main()
