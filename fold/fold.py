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


@njit(cache=True)
def plain_context(ks, i, lo, buf):
    """The kinds of the four words before position i, oldest first, into buf[0:4]. Returns how many."""
    m = min(ORDER - 1, i - lo)
    for j in range(m):
        buf[ORDER - 1 - m + j] = ks[i - m + j]
    return m


@njit(cache=True)
def count_kinds(keys, cnt, tot, n1, n2, n3, nk, ks, start, end):
    """Count kind after kinds, on the plain (unfolded) sentence."""
    buf = np.zeros(ORDER, dtype=np.int32)
    for i in range(start, end):
        m = plain_context(ks, i, 0, buf)
        buf[ORDER - 1] = ks[i]
        kn.update(keys, cnt, tot, n1, n2, n3, nk, buf, ORDER - 1, ORDER - 1 - m)


@njit(cache=True)
def score(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum,
          kk, kc, kt, k1, k2, k3, knk,
          sym, ks, V, tshare, C, mode, start, end, lo, out, parts):
    """log2 P of sym[start:end], each given the words from lo on.

    mode 0: the exact-word counter, with the kinds as its floor (v0).
    mode 1: the kinds say which kind comes next; the exact words only say
            which word of that kind.
    parts[:, 0] = log2 P(kind), parts[:, 1] = log2 P(word | kind).
    """
    buf = np.zeros(ORDER, dtype=np.int32)
    for i in range(start, end):
        w = sym[i]
        k = ks[i]
        m = plain_context(ks, i, lo, buf)
        buf[ORDER - 1] = k
        pk = kn.prob(kk, kc, kt, k1, k2, k3, knk, buf, ORDER - 1, ORDER - 1 - m, k, C)
        pw = kn.prob(wk, wc, wt, w1, w2, w3, wnk, sym, i, lo, w, V)
        pm = kind_mass(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum, sym, i, lo, k, tshare[k])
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


class Fold:
    def __init__(self, train, words, C=400, fold=True, log=print, kind=None):
        t0 = time.time()
        self.log = log
        self.words = list(words)
        self.wid = {w: i for i, w in enumerate(self.words)}
        self.counts = np.bincount(train, minlength=len(words)).astype(np.float64)
        if kind is None:
            kind, self.endings, self.kinfo = K.learn(train, words, C=C, log=log)
        else:
            self.endings, self.kinfo = None, {}
        self.C = int(kind.max()) + 1
        self.kind = kind.astype(np.int32)
        self.size = np.bincount(self.kind, weights=self.counts, minlength=self.C)
        self.t_kinds = time.time() - t0
        n = len(train)
        bits = max(18, int(np.ceil(np.log2(4.2 * n))))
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
        self.Kt = Tables(bits - 1)
        ks = self.kind[train]
        count_kinds(*self.Kt.t(), ks, 0, n)
        self.seconds = time.time() - t0
        log("  counted: word table %.0f%% full, kind table %.0f%% full, %.0f s in all"
            % (100 * self.W.fill(), 100 * self.Kt.fill(), self.seconds))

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

    def G(self):
        return (self.gkeys, self.gsum, self.g1, self.g2, self.g3, self.usum)

    def score_ids(self, sym, parts=None):
        sym = np.asarray(sym, dtype=np.int32)
        ks = self.kind[sym]
        out = np.empty(len(sym) - 1)
        if parts is None:
            parts = np.empty((len(sym) - 1, 2))
        score(*self.W.t(), *self.G(), *self.Kt.t(), sym, ks, self.V, self.tshare, self.C, 1, 1, len(sym), 0, out, parts)
        return out

    def score_words(self, toks):
        """log2 P of toks[1:] given toks[0]."""
        return self.score_ids(self.ids(toks))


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
        seg = held[max(0, s - 8):s + chunk + 1]
        lp = model.score_ids(seg)
        skip = len(seg) - 1 - min(chunk, len(held) - 1 - s)
        tot -= lp[skip:].sum()
        n += len(lp) - skip
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=None)
    ap.add_argument("--C", type=int, default=400)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--half", default="dev", choices=("dev", "test", "both", "none"))
    ap.add_argument("--tag", default="v0")
    a = ap.parse_args()
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts, a.words)
    t0 = time.time()
    model = Fold(train, words, C=a.C, fold=bool(a.fold))
    res = {"tag": a.tag, "words": int(len(train)), "C": a.C, "fold": a.fold,
           "learn_seconds": time.time() - t0, "kinds": model.kinfo}
    res["held_bits_per_word"] = held_bits(model, held)
    print("held-out text: %.3f bits per word | learned in %.0f s" % (res["held_bits_per_word"], res["learn_seconds"]), flush=True)
    for half in {"dev": ("dev",), "test": ("test",), "both": ("dev", "test"), "none": ()}[a.half]:
        t1 = time.time()
        res["blimp_" + half] = blimp(model, half)
        print("BLiMP %s mean %.4f (%.0f s)" % (half, res["blimp_" + half]["MEAN"], time.time() - t1), flush=True)
    name = "fold_%s_%dk" % (a.tag, len(train) // 1000)
    json.dump(res, open(os.path.join(HERE, "runs", name + ".json"), "w"), indent=1)
    print("saved runs/%s.json" % name)


if __name__ == "__main__":
    main()
