"""The spotter: one layer of weights on top of the counter, for what a far word decides.

The counter says  P(word) = P(kind | four kinds before) x P(word | kind, four exact words before).
The spotter re-weighs the second part, for the T most frequent words of the kind:

    P(word | kind, sentence so far) = counter's share x exp(sum of weights), rescaled to sum to one

One row of T weights per thing seen in the sentence so far (hashed together with the kind being
chosen from): each kind and each exact word at each of the D places before, each kind and each word
anywhere earlier in the sentence, and a bias. With all weights zero it is the counter. The weights
are learned in one pass over the text the counter counted: at each word, raise the real word and
lower the others by the share the model gave them. One layer, no attention.

    python spot.py                     # 399 kinds on 9.8M words: learn, held-out bits, open half
Rules and line: DEVLOG.md, "The target João set at 20:17, and the spotter".
"""
import os, sys, time, math, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D_, fold as F, chain as CH          # noqa: E402
import kn                                          # noqa: E402

ORDER = kn.ORDER
M1, M2, S33 = kn.M1, kn.M2, kn.S33
ZERO, ONE = np.uint64(0), np.uint64(1)
MAXH = 24                                          # how far back "anywhere earlier" reaches
MAXF = 12 + 2 * 16 + 3 * MAXH


@njit(cache=True, nogil=True)
def row_of(typ, d, x, k, mask):
    h = (np.uint64(typ * 64 + d) + M1) * M2
    h ^= h >> S33
    h = (h ^ (np.uint64(x) + M1)) * M2
    h ^= h >> S33
    h = (h ^ (np.uint64(k) + M1)) * M2
    h ^= h >> S33
    return np.int64(h & mask)


@njit(cache=True, nogil=True)
def features(sym, ks, s, i, k, D, mask, rows, see, maxw, coarse):
    """Rows of what is seen before position i in a sentence that began at s.
    see: 1 = kinds by place, 2 = words by place, 4 = kinds anywhere, 8 = words anywhere,
    16 = pairs at places 1 and 2, 32 = the three places before, 64 = the kind at 1 with each kind anywhere."""
    n = 0
    rows[n] = row_of(0, 0, 0, k, mask)
    n += 1
    for d in range(1, D + 1):
        j = i - d
        if j < s:
            rows[n] = row_of(1, d, 0, k, mask)             # the sentence began d places back
            n += 1
            break
        if see & 1:
            rows[n] = row_of(2, d, ks[j], k, mask)
            n += 1
        if (see & 2) and sym[j] < maxw:
            rows[n] = row_of(3, d, sym[j], k, mask)
            n += 1
    lo = max(s, i - MAXH)
    for j in range(lo, i):
        dk = False
        dw = False
        for j2 in range(lo, j):
            if ks[j2] == ks[j]:
                dk = True
            if sym[j2] == sym[j]:
                dw = True
        if (see & 4) and not dk:
            rows[n] = row_of(4, 0, ks[j], k, mask)
            n += 1
        if (see & 8) and not dw and sym[j] < maxw:
            rows[n] = row_of(5, 0, sym[j], k, mask)
            n += 1
        if (see & 64) and not dk and j < i - 1:
            rows[n] = row_of(11, 0, ks[j] * 1024 + ks[i - 1], k, mask)
            n += 1
    NO = 1023                                              # no item there: the sentence had not begun
    k1 = ks[i - 1] if i - 1 >= s else NO
    k2 = ks[i - 2] if i - 2 >= s else NO
    k3 = ks[i - 3] if i - 3 >= s else NO
    c1 = coarse[k1] if k1 != NO else 127
    c2 = coarse[k2] if k2 != NO else 127
    if see & 16:
        rows[n] = row_of(6, 0, k1 * 1024 + k2, k, mask)
        n += 1
        rows[n] = row_of(7, 0, c1 * 1024 + k2, k, mask)
        n += 1
        if i - 2 >= s and sym[i - 2] < maxw:
            rows[n] = row_of(10, c1, sym[i - 2], k, mask)
            n += 1
    if see & 32:
        rows[n] = row_of(9, 0, (k1 * 1024 + k2) * 1024 + k3, k, mask)
        n += 1
        rows[n] = row_of(8, 0, (c1 * 128 + c2) * 1024 + k3, k, mask)
        n += 1
    return n


@njit(cache=True, nogil=True)
def loo_chain(keys, cnt, sym, i, lo, cold, aff):
    """What taking this one sighting of the word at i out of the counts would change: cold[n] = the
    count of its run of n words, aff[n] = whether that count would drop (the longest always; a
    shorter one only if the run above it was seen just this once). The reverse of kn.update."""
    for n in range(ORDER + 1):
        cold[n] = 0
        aff[n] = False
    a = True
    for n in range(min(ORDER, i - lo + 1), 0, -1):
        slot = kn.find(keys, kn.gram_key(sym, i, n))
        c = cnt[slot] if keys[slot] != ZERO else 1     # a run of the counted text that the table does not hold was seen once and left out (fast.Words.big)
        cold[n] = c
        aff[n] = a
        a = a and c == 1


@njit(cache=True, nogil=True)
def top_probs(keys, cnt, tot, n1, n2, n3, nk, sym, i, lo, cand, nc, vocab, out, wtrue, cold, aff):
    """kn.prob of each of cand[:nc] after the words before position i (the same numbers, the
    contexts looked up once). With wtrue >= 0 the sighting of wtrue at i is left out of the
    counts first (see loo_chain), so the text can be scored as if it had not been counted."""
    t0 = nk[0, 0]
    b1, b2, b3 = nk[0, 1], nk[0, 2], nk[0, 3]
    if wtrue >= 0 and aff[1]:
        t0 -= 1
        if cold[1] == 1:
            b1 -= 1
        elif cold[1] == 2:
            b2 -= 1
            b1 += 1
        elif cold[1] == 3:
            b3 -= 1
            b2 += 1
    if t0 > 0:
        d1, d2, d3 = kn._discounts(nk, 1)
        gamma = d1 * b1 + d2 * b2 + d3 * b3
        for t in range(nc):
            key = (np.uint64(1) * M2)
            key = (key ^ (np.uint64(cand[t]) + M1)) * M2
            key ^= key >> S33
            if key == ZERO:
                key = ONE
            slot = kn.find(keys, key)
            c = cnt[slot] if keys[slot] == key else 0
            if aff[1] and cand[t] == wtrue:
                c -= 1
            disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
            out[t] = (max(c - disc, 0.0) + gamma / vocab) / t0
    else:
        for t in range(nc):
            out[t] = 1.0 / vocab
    hist = min(ORDER - 1, i - lo)
    for n in range(2, hist + 2):
        ckey = kn.gram_key(sym, i - 1, n - 1)
        cslot = kn.find(keys, ckey)
        if keys[cslot] != ckey or tot[cslot] == 0:
            break
        tt = tot[cslot]
        a1, a2, a3 = n1[cslot], n2[cslot], n3[cslot]
        loo = wtrue >= 0 and aff[n]
        if loo:
            tt -= 1
            if cold[n] == 1:
                a1 -= 1
            elif cold[n] == 2:
                a2 -= 1
                a1 += 1
            elif cold[n] == 3:
                a3 -= 1
                a2 += 1
            if tt <= 0:
                break
        hp = np.uint64(n) * M2
        for q in range(i - n + 1, i):
            hp = (hp ^ (np.uint64(sym[q]) + M1)) * M2
            hp ^= hp >> S33
        d1, d2, d3 = kn._discounts(nk, n)
        gamma = d1 * a1 + d2 * a2 + d3 * a3
        for t in range(nc):
            h = (hp ^ (np.uint64(cand[t]) + M1)) * M2
            h ^= h >> S33
            if h == ZERO:
                h = ONE
            slot = kn.find(keys, h)
            c = cnt[slot] if keys[slot] == h else 0
            if loo and cand[t] == wtrue:
                c -= 1
            disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
            out[t] = (max(c - disc, 0.0) + gamma * out[t]) / tt


@njit(cache=True, nogil=True)
def kind_mass_loo(keys, cnt, tot, n1, n2, n3, nk, gkeys, gsum, g1, g2, g3, usum, sym, i, lo, k, base, cold, aff):
    """fold.kind_mass for the kind of the word at i, with this sighting of that word left out."""
    p = base
    t0 = nk[0, 0]
    b1, b2, b3 = nk[0, 1], nk[0, 2], nk[0, 3]
    u0, u1, u2, u3 = usum[k, 0], usum[k, 1], usum[k, 2], usum[k, 3]
    if aff[1]:
        t0 -= 1
        u0 -= 1
        if cold[1] == 1:
            b1 -= 1
            u1 -= 1
        elif cold[1] == 2:
            b2 -= 1
            b1 += 1
            u2 -= 1
            u1 += 1
        elif cold[1] == 3:
            b3 -= 1
            b2 += 1
            u3 -= 1
            u2 += 1
    if t0 > 0:
        d1, d2, d3 = kn._discounts(nk, 1)
        gamma = d1 * b1 + d2 * b2 + d3 * b3
        p = (u0 - d1 * u1 - d2 * u2 - d3 * u3 + gamma * p) / t0
    hist = min(ORDER - 1, i - lo)
    for n in range(2, hist + 2):
        ckey = kn.gram_key(sym, i - 1, n - 1)
        cslot = kn.find(keys, ckey)
        if keys[cslot] != ckey or tot[cslot] == 0:
            break
        tt = tot[cslot]
        a1, a2, a3 = n1[cslot], n2[cslot], n3[cslot]
        gk = F.mix(ckey, k)
        gs = kn.find(gkeys, gk)
        s0 = s1 = s2 = s3 = 0
        if gkeys[gs] == gk:
            s0, s1, s2, s3 = gsum[gs], g1[gs], g2[gs], g3[gs]
        if aff[n]:
            tt -= 1
            s0 -= 1
            if cold[n] == 1:
                a1 -= 1
                s1 -= 1
            elif cold[n] == 2:
                a2 -= 1
                a1 += 1
                s2 -= 1
                s1 += 1
            elif cold[n] == 3:
                a3 -= 1
                a2 += 1
                s3 -= 1
                s2 += 1
            if tt <= 0:
                break
        d1, d2, d3 = kn._discounts(nk, n)
        num = s0 - d1 * s1 - d2 * s2 - d3 * s3
        gamma = d1 * a1 + d2 * a2 + d3 * a3
        p = (num + gamma * p) / tt
    return p


@njit(cache=True, nogil=True)
def run(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum, sym, ks, sent, V, tshare,
        top, ntop, slot, Wt, acc, coarse, lr, D, see, start, end, step, out, stats, loo):
    """For positions start, start+step, ... < end: the spotter's log2 P(word | kind, sentence so far)
    into out (if out has room), and, if lr > 0, one learning step after each guess. With loo the
    counter's shares leave out the sighting being guessed (for text the counter has counted).
    stats: positions, bits by the counter, bits by the spotter (before its step)."""
    T = top.shape[1]
    mask = np.uint64(Wt.shape[0] - 1)
    pw = np.zeros(T)
    f = np.zeros(T)
    e = np.zeros(T)
    g = np.zeros(T)
    one = np.zeros(1)
    onec = np.zeros(1, dtype=np.int32)
    cold = np.zeros(ORDER + 1, dtype=np.int64)
    aff = np.zeros(ORDER + 1, dtype=np.bool_)
    rows = np.zeros(MAXF, dtype=np.int64)
    keep = out.shape[0] > 0
    for i in range(start, end, step):
        k = ks[i]
        w = sym[i]
        nc = ntop[k]
        wtrue = -1
        if loo:
            loo_chain(wk, wc, sym, i, 0, cold, aff)
            wtrue = w
            pm = kind_mass_loo(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum, sym, i, 0, k, tshare[k], cold, aff)
        else:
            pm = F.kind_mass(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum, sym, i, 0, k, tshare[k])
        top_probs(wk, wc, wt, w1, w2, w3, wnk, sym, i, 0, top[k], nc, V, pw, wtrue, cold, aff)
        nf = features(sym, ks, sent[i], i, k, D, mask, rows, see, 1 << 30, coarse)
        for t in range(nc):
            f[t] = 0.0
        for r in range(nf):
            row = Wt[rows[r]]
            for t in range(nc):
                f[t] += row[t]
        z = pm
        for t in range(nc):
            x = min(max(f[t], -30.0), 30.0)
            e[t] = pw[t] * math.exp(x)
            z += e[t] - pw[t]
        y = slot[w] if w < slot.shape[0] else -1
        if y >= 0:
            mine = pw[y]
            new = e[y]
        else:
            onec[0] = w
            top_probs(wk, wc, wt, w1, w2, w3, wnk, sym, i, 0, onec, 1, V, one, wtrue, cold, aff)
            mine = one[0]
            new = mine
        before = min(1.0, mine / pm)
        after = min(1.0, new / z)
        stats[0] += 1
        stats[1] -= math.log2(max(before, 1e-300))
        stats[2] -= math.log2(max(after, 1e-300))
        if keep:
            out[(i - start) // step] = math.log2(max(after, 1e-300))
        if lr > 0.0:
            gg = 0.0
            for t in range(nc):
                g[t] = e[t] / z - (1.0 if t == y else 0.0)
                gg += g[t] * g[t]
            if gg > 1e-12:
                for r in range(nf):
                    row = Wt[rows[r]]
                    arow = acc[rows[r]]
                    for t in range(nc):                    # every weight keeps its own step size
                        a = arow[t] + g[t] * g[t]
                        arow[t] = a
                        row[t] -= lr * g[t] / math.sqrt(a + 1e-12)


@njit(cache=True, nogil=True)
def kinds_all(keys, cnt, tot, n1, n2, n3, nk, x, off, gran, gmap, lens, C, out, ktrue, cold, aff):
    """chain.prob_all: out[k] = P(k | the kinds before). With ktrue >= 0 this sighting of ktrue is
    left out of the chain's counts first (the reverse of chain.update)."""
    L = lens.shape[0]
    if ktrue >= 0:
        a = True
        for lev in range(L - 1, -1, -1):
            if lens[lev] > 0:
                ckey = CH.view_key(lev, x, off, gran, gmap, lens[lev], 0)
            else:
                ckey = np.uint64(lev + 1) * M2
            key = CH.with_kind(ckey, ktrue)
            slot = kn.find(keys, key)
            c = cnt[slot] if keys[slot] == key else 0
            cold[lev] = c
            aff[lev] = a
            a = a and c == 1
    for k in range(C):
        out[k] = 1.0 / C
    for lev in range(L):
        if lens[lev] > 0:
            ckey = CH.view_key(lev, x, off, gran, gmap, lens[lev], 0)
            cslot = kn.find(keys, ckey)
            if keys[cslot] != ckey or tot[cslot] == 0:
                break
            t = float(tot[cslot])
            a1, a2, a3 = n1[cslot], n2[cslot], n3[cslot]
        else:
            ckey = np.uint64(lev + 1) * M2
            t = float(nk[0, 0])
            if t == 0:
                break
            a1, a2, a3 = nk[0, 1], nk[0, 2], nk[0, 3]
        loo = ktrue >= 0 and aff[lev]
        if loo:
            t -= 1.0
            if cold[lev] == 1:
                a1 -= 1
            elif cold[lev] == 2:
                a2 -= 1
                a1 += 1
            elif cold[lev] == 3:
                a3 -= 1
                a2 += 1
            if t <= 0.0:
                break
        d1, d2, d3 = kn._discounts(nk, lev + 1)
        gamma = d1 * a1 + d2 * a2 + d3 * a3
        for k in range(C):
            key = CH.with_kind(ckey, k)
            slot = kn.find(keys, key)
            c = cnt[slot] if keys[slot] == key else 0
            if loo and k == ktrue:
                c -= 1
            disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
            out[k] = (max(c - disc, 0.0) + gamma * out[k]) / t


@njit(cache=True, nogil=True)
def run_kinds(keys, cnt, tot, n1, n2, n3, nk, X, off, gran, gmap, lens, C, sym, ks, sent,
              Wk, acc, coarse, og, lr, D, see, maxw, start, end, step, out, stats, loo):
    """The same one level up: the spotter's log2 P(kind | sentence so far), and its learning step.
    Columns of Wk past C are weights shared by a group of kinds (og[q, c] = the column of kind c's
    group at grain q): what is learned about one kind of a group reaches the others."""
    mask = np.uint64(Wk.shape[0] - 1)
    CW = Wk.shape[1]
    pk = np.zeros(C)
    f = np.zeros(C)
    fs = np.zeros(CW)
    g = np.zeros(CW)
    cold = np.zeros(8, dtype=np.int64)
    aff = np.zeros(8, dtype=np.bool_)
    rows = np.zeros(MAXF, dtype=np.int64)
    keep = out.shape[0] > 0
    for i in range(start, end, step):
        k = ks[i]
        kinds_all(keys, cnt, tot, n1, n2, n3, nk, X[i], off, gran, gmap, lens, C, pk, k if loo else -1, cold, aff)
        nf = features(sym, ks, sent[i], i, 0, D, mask, rows, see, maxw, coarse)
        for c in range(CW):
            fs[c] = 0.0
        for r in range(nf):
            row = Wk[rows[r]]
            for c in range(CW):
                fs[c] += row[c]
        for c in range(C):
            v = fs[c]
            for q in range(og.shape[0]):
                v += fs[og[q, c]]
            f[c] = v
        z = 0.0
        for c in range(C):
            g[c] = pk[c] * math.exp(min(max(f[c], -30.0), 30.0))
            z += g[c]
        after = g[k] / z
        stats[0] += 1
        stats[1] -= math.log2(max(pk[k], 1e-300))
        stats[2] -= math.log2(max(after, 1e-300))
        if keep:
            out[(i - start) // step] = math.log2(max(after, 1e-300))
        if lr > 0.0:
            gg = 0.0
            for c in range(C, CW):
                g[c] = 0.0
            for c in range(C):
                g[c] = g[c] / z - (1.0 if c == k else 0.0)
                gg += g[c] * g[c]
                for q in range(og.shape[0]):
                    g[og[q, c]] += g[c]
            if gg > 1e-12:
                for r in range(nf):
                    row = Wk[rows[r]]
                    arow = acc[rows[r]]
                    for c in range(CW):
                        a = arow[c] + g[c] * g[c]
                        arow[c] = a
                        row[c] -= lr * g[c] / math.sqrt(a + 1e-12)


@njit(cache=True, nogil=True)
def word_base(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum, sym, ks, V, tshare,
              top, ntop, slot, start, end, step, loo, PW, PM, MINE, j):
    """What the word part starts from, without its weights, for positions start, start+step, ... < end,
    written from row j on: the counter's share of each of the kind's top words (PW), of the whole kind
    (PM) and of the word that is there (MINE). loo as in run. This is all of the word part that needs
    the counter's tables; the weights can then be learned elsewhere (spot_card.py)."""
    T = top.shape[1]
    pw = np.zeros(T)
    one = np.zeros(1)
    onec = np.zeros(1, dtype=np.int32)
    cold = np.zeros(ORDER + 1, dtype=np.int64)
    aff = np.zeros(ORDER + 1, dtype=np.bool_)
    for i in range(start, end, step):
        k = ks[i]
        w = sym[i]
        nc = ntop[k]
        wtrue = -1
        if loo:
            loo_chain(wk, wc, sym, i, 0, cold, aff)
            wtrue = w
            pm = kind_mass_loo(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum, sym, i, 0, k, tshare[k], cold, aff)
        else:
            pm = F.kind_mass(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum, sym, i, 0, k, tshare[k])
        top_probs(wk, wc, wt, w1, w2, w3, wnk, sym, i, 0, top[k], nc, V, pw, wtrue, cold, aff)
        for t in range(nc):
            PW[j, t] = pw[t]
        for t in range(nc, T):
            PW[j, t] = 0.0
        PM[j] = pm
        y = slot[w] if w < slot.shape[0] else -1
        if y >= 0:
            MINE[j] = pw[y]
        else:
            onec[0] = w
            top_probs(wk, wc, wt, w1, w2, w3, wnk, sym, i, 0, onec, 1, V, one, wtrue, cold, aff)
            MINE[j] = one[0]
        j += 1


# ---------------------------------------------------------------- the chain's guess for all kinds, fast
# kinds_all asks the chain's table 2,000 times per word. The same numbers come much faster from the
# counts laid out for it once: every kind after nothing, after one kind and after two kinds as plain
# arrays, and after three and four kinds as a short list of the kinds that did follow.

@njit(cache=True, nogil=True)
def ctx_key(lev, items):
    """chain.view_key of the plain reading: `items` are the lev kinds before, farthest first."""
    h = np.uint64(lev + 1) * M2
    for q in range(lev):
        h = (h ^ (np.uint64(items[q]) + M1)) * M2
        h ^= h >> S33
    if lev > 0 and h == ZERO:
        h = ONE
    return h


@njit(cache=True)
def lay_dense(keys, cnt, tot, n1, n2, n3, C, c0, c1, s1, c2, s2):
    """Counts after nothing (c0), after one item (c1[a], stats s1[a] = total, seen once, twice, more)
    and after two items (c2[a * (C + 1) + b], a the farther one). Item C stands for "no word there"."""
    items = np.zeros(2, dtype=np.int64)
    k0 = np.uint64(1) * M2
    for k in range(C):
        key = CH.with_kind(k0, k)
        sl = kn.find(keys, key)
        c0[k] = cnt[sl] if keys[sl] == key else 0
    for a in range(C + 1):
        items[0] = a if a < C else 2 * C
        ck = ctx_key(1, items)
        sl = kn.find(keys, ck)
        if keys[sl] != ck or tot[sl] == 0:
            continue
        s1[a, 0], s1[a, 1], s1[a, 2], s1[a, 3] = tot[sl], n1[sl], n2[sl], n3[sl]
        for k in range(C):
            key = CH.with_kind(ck, k)
            sl = kn.find(keys, key)
            c1[a, k] = cnt[sl] if keys[sl] == key else 0
    for a in range(C + 1):
        items[0] = a if a < C else 2 * C
        for b in range(C + 1):
            items[1] = b if b < C else 2 * C
            ck = ctx_key(2, items)
            sl = kn.find(keys, ck)
            if keys[sl] != ck or tot[sl] == 0:
                continue
            j = a * (C + 1) + b
            s2[j, 0], s2[j, 1], s2[j, 2], s2[j, 3] = tot[sl], n1[sl], n2[sl], n3[sl]
            for k in range(C):
                key = CH.with_kind(ck, k)
                sl = kn.find(keys, key)
                c2[j, k] = cnt[sl] if keys[sl] == key else 0


@njit(cache=True)
def far_keys(X, lev, RW, out):
    items = np.zeros(4, dtype=np.int64)
    for i in range(X.shape[0]):
        for q in range(lev):
            items[q] = X[i, RW + lev - q]
        out[i] = ctx_key(lev, items)


@njit(cache=True)
def lay_lists(keys, cnt, tot, n1, n2, n3, C, ukeys, pair, off, fk, fc, st):
    """For each context in ukeys: its total and how many followers were seen once, twice, more (st),
    and the kinds that followed it with their counts (fk, fc from off[u] to off[u + 1]).
    pair: the (context, kind) pairs of the text, in order, as context * C + kind."""
    for u in range(len(ukeys)):
        sl = kn.find(keys, ukeys[u])
        if keys[sl] == ukeys[u]:
            st[u, 0], st[u, 1], st[u, 2], st[u, 3] = tot[sl], n1[sl], n2[sl], n3[sl]
    off[:] = 0
    for j in range(len(pair)):
        u = pair[j] // C
        k = pair[j] % C
        off[u + 1] += 1
        fk[j] = k
        key = CH.with_kind(ukeys[u], k)
        sl = kn.find(keys, key)
        fc[j] = cnt[sl] if keys[sl] == key else 0
    for u in range(len(ukeys)):
        off[u + 1] += off[u]


@njit(cache=True, nogil=True)
def followed(off, fk, fc, u, k):
    """How often kind k followed context u (the kinds of a context stand in order)."""
    lo = off[u]
    hi = off[u + 1]
    while lo < hi:
        mid = (lo + hi) // 2
        if fk[mid] < k:
            lo = mid + 1
        else:
            hi = mid
    if lo < off[u + 1] and fk[lo] == k:
        return fc[lo]
    return 0


@njit(cache=True, nogil=True)
def kinds_all_fast(nk, c0, c1, s1, c2, s2, id3, off3, fk3, fc3, st3, id4, off4, fk4, fc4, st4,
                   x, i, RW, C, out, ktrue, cold, aff):
    """kinds_all for word i of the text the lists were laid out for: the same numbers."""
    a1i = x[RW + 1] if x[RW + 1] < C else C
    a2i = x[RW + 2] if x[RW + 2] < C else C
    j2 = a2i * (C + 1) + a1i
    u3 = id3[i]
    u4 = id4[i]
    if ktrue >= 0:
        a = True
        for lev in range(4, -1, -1):
            if lev == 4:
                c = followed(off4, fk4, fc4, u4, ktrue)
            elif lev == 3:
                c = followed(off3, fk3, fc3, u3, ktrue)
            elif lev == 2:
                c = c2[j2, ktrue]
            elif lev == 1:
                c = c1[a1i, ktrue]
            else:
                c = c0[ktrue]
            cold[lev] = c
            aff[lev] = a
            a = a and c == 1
    for k in range(C):
        out[k] = 1.0 / C
    for lev in range(5):
        if lev == 0:
            t = float(nk[0, 0])
            b1, b2, b3 = nk[0, 1], nk[0, 2], nk[0, 3]
        elif lev == 1:
            t = float(s1[a1i, 0])
            b1, b2, b3 = s1[a1i, 1], s1[a1i, 2], s1[a1i, 3]
        elif lev == 2:
            t = float(s2[j2, 0])
            b1, b2, b3 = s2[j2, 1], s2[j2, 2], s2[j2, 3]
        elif lev == 3:
            t = float(st3[u3, 0])
            b1, b2, b3 = st3[u3, 1], st3[u3, 2], st3[u3, 3]
        else:
            t = float(st4[u4, 0])
            b1, b2, b3 = st4[u4, 1], st4[u4, 2], st4[u4, 3]
        if t == 0.0:
            break
        loo = ktrue >= 0 and aff[lev]
        if loo:
            t -= 1.0
            if cold[lev] == 1:
                b1 -= 1
            elif cold[lev] == 2:
                b2 -= 1
                b1 += 1
            elif cold[lev] == 3:
                b3 -= 1
                b2 += 1
            if t <= 0.0:
                break
        d1, d2, d3 = kn._discounts(nk, lev + 1)
        gamma = d1 * b1 + d2 * b2 + d3 * b3
        if lev <= 2:
            row = c0 if lev == 0 else (c1[a1i] if lev == 1 else c2[j2])
            for k in range(C):
                c = row[k]
                if loo and k == ktrue:
                    c -= 1
                disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
                out[k] = (max(c - disc, 0.0) + gamma * out[k]) / t
        else:
            g = gamma / t
            for k in range(C):
                out[k] *= g
            if lev == 3:
                lo, hi = off3[u3], off3[u3 + 1]
            else:
                lo, hi = off4[u4], off4[u4 + 1]
            for j in range(lo, hi):
                if lev == 3:
                    k = fk3[j]
                    c = fc3[j]
                else:
                    k = fk4[j]
                    c = fc4[j]
                if loo and k == ktrue:
                    c -= 1
                disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
                out[k] += max(c - disc, 0.0) / t


@njit(cache=True, nogil=True)
def run_kinds_fast(nk, c0, c1, s1, c2, s2, id3, off3, fk3, fc3, st3, id4, off4, fk4, fc4, st4, RW,
                   X, C, sym, ks, sent, Wk, acc, coarse, og, lr, D, see, maxw, small, start, end, step, stats):
    """run_kinds for the text the lists were laid out for, learning only (loo): the chain's guess from
    the lists, and a weight is only stepped where the push on its kind is larger than `small`."""
    mask = np.uint64(Wk.shape[0] - 1)
    CW = Wk.shape[1]
    pk = np.zeros(C)
    f = np.zeros(C)
    fs = np.zeros(CW)
    g = np.zeros(CW)
    act = np.zeros(CW, dtype=np.int64)
    cold = np.zeros(8, dtype=np.int64)
    aff = np.zeros(8, dtype=np.bool_)
    rows = np.zeros(MAXF, dtype=np.int64)
    for i in range(start, end, step):
        k = ks[i]
        kinds_all_fast(nk, c0, c1, s1, c2, s2, id3, off3, fk3, fc3, st3, id4, off4, fk4, fc4, st4,
                       X[i], i, RW, C, pk, k, cold, aff)
        nf = features(sym, ks, sent[i], i, 0, D, mask, rows, see, maxw, coarse)
        for c in range(CW):
            fs[c] = 0.0
        for r in range(nf):
            row = Wk[rows[r]]
            for c in range(CW):
                fs[c] += row[c]
        for c in range(C):
            v = fs[c]
            for q in range(og.shape[0]):
                v += fs[og[q, c]]
            f[c] = v
        z = 0.0
        for c in range(C):
            g[c] = pk[c] * math.exp(min(max(f[c], -30.0), 30.0))
            z += g[c]
        after = g[k] / z
        stats[0] += 1
        stats[1] -= math.log2(max(pk[k], 1e-300))
        stats[2] -= math.log2(max(after, 1e-300))
        na = 0
        for c in range(C, CW):
            g[c] = 0.0
        for c in range(C):
            g[c] = g[c] / z - (1.0 if c == k else 0.0)
            for q in range(og.shape[0]):
                g[og[q, c]] += g[c]
            if g[c] > small or g[c] < -small:
                act[na] = c
                na += 1
        for c in range(C, CW):
            if g[c] > small or g[c] < -small:
                act[na] = c
                na += 1
        for r in range(nf):
            row = Wk[rows[r]]
            arow = acc[rows[r]]
            for q in range(na):
                c = act[q]
                a = arow[c] + g[c] * g[c]
                arow[c] = a
                row[c] -= lr * g[c] / math.sqrt(a + 1e-12)


class Lists:
    """The chain's counts laid out for kinds_all_fast, for one text (the one the chain counted)."""

    def __init__(self, m, X, ks):
        t0 = time.process_time()
        C = m.C
        K = m.K
        kt = (K.keys, K.cnt, K.tot, K.n1, K.n2, K.n3)
        self.c0 = np.zeros(C, dtype=np.int32)
        self.c1 = np.zeros((C + 1, C), dtype=np.int32)
        self.s1 = np.zeros((C + 1, 4), dtype=np.int64)
        self.c2 = np.zeros(((C + 1) * (C + 1), C), dtype=np.int32)
        self.s2 = np.zeros(((C + 1) * (C + 1), 4), dtype=np.int64)
        lay_dense(*kt, C, self.c0, self.c1, self.s1, self.c2, self.s2)
        self.far = []
        N = X.shape[0]
        for lev in (3, 4):
            key = np.empty(N, dtype=np.uint64)
            far_keys(X, lev, F.RW, key)
            ukeys, ids = np.unique(key, return_inverse=True)
            del key
            ids = ids.astype(np.int64)
            pair = np.unique(ids * C + ks.astype(np.int64))
            off = np.zeros(len(ukeys) + 1, dtype=np.int64)
            fk = np.zeros(len(pair), dtype=np.int32)
            fc = np.zeros(len(pair), dtype=np.int32)
            st = np.zeros((len(ukeys), 4), dtype=np.int64)
            lay_lists(*kt, C, ukeys, pair, off, fk, fc, st)
            self.far.append((ids.astype(np.int32), off, fk, fc, st))
        self.nk = m.knk[0]
        self.seconds = time.process_time() - t0

    def t(self):
        return (self.nk, self.c0, self.c1, self.s1, self.c2, self.s2, *self.far[0], *self.far[1], F.RW)


def sentence_starts(sym, is_end, line_starts=None):
    """For every position, where its sentence began (after the last . ? ! or line start)."""
    n = len(sym)
    cut = np.zeros(n + 1, dtype=bool)
    cut[0] = True
    cut[1:][is_end[sym]] = True
    if line_starts is not None:
        cut[line_starts[line_starts <= n]] = True
    idx = np.where(cut[:n], np.arange(n), 0)
    return np.maximum.accumulate(idx)


class Spotter:
    def __init__(self, model, T=64, D=8, bits=22, see=15, minc=5, kbits=20, maxw=30000, parts=3, ksee=None, a0=1.0, fast=True, small=0.0, tie=0):
        self.m = model
        self.D, self.see, self.maxw, self.parts = D, see, maxw, parts
        self.ksee = see if ksee is None else ksee
        self.fast, self.small, self.lists, self.seconds_lists = fast, small, None, 0.0
        self.coarse = np.ascontiguousarray(model.gmap[1, :model.C]).astype(np.int32)
        C = model.C
        # tie: weights shared by a group of kinds, at 1 grain (64 groups) or 2 (64 and 16)
        sizes = [int(model.gmap[q + 1, :C].max()) + 1 for q in range(tie)]
        self.og = np.zeros((tie, C), dtype=np.int32)
        for q in range(tie):
            self.og[q] = C + sum(sizes[:q]) + model.gmap[q + 1, :C]
        self.Wk = np.zeros((1 << kbits if parts & 2 else 1, C + sum(sizes)), dtype=np.float32)
        self.acck = np.full(self.Wk.shape, a0, dtype=np.float32)
        self.top = np.zeros((C, T), dtype=np.int32)
        self.ntop = np.zeros(C, dtype=np.int32)
        self.slot = np.full(model.V, -1, dtype=np.int32)
        # the first T words of every kind that were seen minc times or more (ids come in order of falling frequency)
        elig = np.nonzero(np.asarray(model.counts[:model.V]) >= minc)[0]
        ke = np.asarray(model.kind)[elig].astype(np.int64)
        order = np.argsort(ke, kind="stable")
        rank = np.empty(len(elig), dtype=np.int64)
        rank[order] = np.arange(len(elig)) - np.searchsorted(ke[order], np.arange(C))[ke[order]]
        sel = rank < T
        self.slot[elig[sel]] = rank[sel]
        self.top[ke[sel], rank[sel]] = elig[sel]
        self.ntop[:] = np.minimum(np.bincount(ke, minlength=C), T)
        self.W = np.zeros((1 << bits, T), dtype=np.float32)
        self.acc = np.full(self.W.shape, a0, dtype=np.float32)
        self.is_end = np.zeros(model.V, dtype=bool)
        for p in (".", "?", "!"):
            self.is_end[model.wid[p]] = True
        self.seconds = 0.0

    def _args(self, sym, ks, sent):
        m = self.m
        return (*m.W.t(), *m.G(), sym, ks, sent, m.V, m.tshare, self.top, self.ntop, self.slot, self.W, self.acc, self.coarse)

    def _kargs(self, X, sym, ks, sent):
        m = self.m
        return (m.K.keys, m.K.cnt, m.K.tot, m.K.n1, m.K.n2, m.K.n3, m.knk[0], X, m.off[0], m.gran[0], m.gmap,
                m.lens[0, :m.nlev[0]], m.C, sym, ks, sent, self.Wk, self.acck, self.coarse, self.og)

    def learn(self, train, line_starts, lr=0.1, klr=0.1, step=1, threads=4, start=0, end=None):
        """One pass. Returns (positions, counter's bits, spotter's bits as it went) for the word inside
        its kind, and the same for the kind."""
        t0 = time.process_time()
        train = np.asarray(train, dtype=np.int32)
        ks = self.m.kind[train].astype(np.int32)
        sent = sentence_starts(train, self.is_end, line_starts)
        end = len(train) if end is None else end
        cuts = np.linspace(max(start, 1), end, threads + 1).astype(np.int64)
        stats = [np.zeros(3) for _ in range(threads)]
        kstats = [np.zeros(3) for _ in range(threads)]
        none = np.zeros(0)
        X = self.m.stack(ks) if self.parts & 2 else None
        if self.parts & 2 and self.fast and self.lists is None:
            self.lists = Lists(self.m, X, ks)
            self.seconds_lists = self.lists.seconds

        def work(j):
            if self.parts & 1:
                run(*self._args(train, ks, sent), lr, self.D, self.see, cuts[j], cuts[j + 1], step, none, stats[j], True)
            if self.parts & 2 and self.fast:
                run_kinds_fast(*self.lists.t(), X, self.m.C, train, ks, sent, self.Wk, self.acck, self.coarse, self.og, klr, self.D, self.ksee,
                               self.maxw, self.small, cuts[j], cuts[j + 1], step, kstats[j])
            elif self.parts & 2:
                run_kinds(*self._kargs(X, train, ks, sent), klr, self.D, self.ksee, self.maxw, cuts[j], cuts[j + 1], step, none, kstats[j], True)
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(work, range(threads)))
        self.seconds += time.process_time() - t0
        s = np.sum(stats, axis=0) + 1e-9
        q = np.sum(kstats, axis=0) + 1e-9
        return int(max(s[0], q[0])), s[1] / s[0], s[2] / s[0], q[1] / q[0], q[2] / q[0]

    def word_bases(self, sym, start, end, step, loo, threads=4, ks=None):
        """word_base for the positions start, start+step, ... < end of sym, on several cores.
        Returns (PW [n, T], PM [n], MINE [n]) as float32. ks: the kinds of sym, if at hand."""
        sym = np.asarray(sym, dtype=np.int32)
        if ks is None:
            ks = self.m.kind[sym].astype(np.int32)
        n = len(range(start, end, step))
        PW = np.zeros((n, self.top.shape[1]), dtype=np.float32)
        PM = np.zeros(n, dtype=np.float32)
        MINE = np.zeros(n, dtype=np.float32)
        cuts = np.linspace(0, n, threads + 1).astype(np.int64)
        m = self.m

        def work(q):
            a, b = int(cuts[q]), int(cuts[q + 1])
            if b > a:
                word_base(*m.W.t(), *m.G(), sym, ks, m.V, m.tshare, self.top, self.ntop, self.slot,
                          start + a * step, start + b * step, step, loo, PW, PM, MINE, a)
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(work, range(threads)))
        return PW, PM, MINE

    def kinds(self, sym, sent):
        """log2 P(kind | sentence so far) for sym[1:]."""
        sym = np.asarray(sym, dtype=np.int32)
        ks = self.m.kind[sym].astype(np.int32)
        out = np.empty(len(sym) - 1)
        run_kinds(*self._kargs(self.m.stack(ks), sym, ks, sent), 0.0, self.D, self.ksee, self.maxw, 1, len(sym), 1, out, np.zeros(3), False)
        return out

    def within(self, sym, sent):
        """log2 P(word | kind, sentence so far) for sym[1:]."""
        sym = np.asarray(sym, dtype=np.int32)
        ks = self.m.kind[sym].astype(np.int32)
        out = np.empty(len(sym) - 1)
        run(*self._args(sym, ks, sent), 0.0, self.D, self.see, 1, len(sym), 1, out, np.zeros(3), False)
        return out

    def score_ids(self, sym, sent=None, split=False):
        sym = np.asarray(sym, dtype=np.int32)
        parts = np.empty((len(sym) - 1, 2))
        self.m.score_ids(sym, parts)
        if sent is None:
            sent = np.ones(len(sym), dtype=np.int64)            # one sentence after the first token
        kd = self.kinds(sym, sent) if self.parts & 2 else parts[:, 0]
        wd = self.within(sym, sent) if self.parts & 1 else parts[:, 1]
        if split:                                               # the counter's two parts and the spotter's two
            return parts[:, 0], parts[:, 1], kd, wd
        return kd + wd

    def score_words(self, toks):
        return self.score_ids(self.m.ids(toks))

    def held_logs(self, held, chunk=50_000):
        held = np.asarray(held, dtype=np.int32)
        is_end = self.is_end
        sent_all = sentence_starts(held, is_end)
        out = []
        for s in range(0, len(held) - 1, chunk):
            a = max(0, s - 64)
            seg = held[a:s + chunk + 1]
            lp = self.score_ids(seg, np.maximum(sent_all[a:s + chunk + 1] - a, 0))
            skip = len(seg) - 1 - min(chunk, len(held) - 1 - s)
            out.append(lp[skip:])
        return np.concatenate(out)


def exam(sp, half="dev"):
    """Per family: right by the counter, with the spotter on the word only, on the kind only, on both.
    Also every pair's word-by-word guesses (for mixing counters later)."""
    fam, logs = {}, {}
    for name, pairs in D_.blimp_pairs(half).items():
        ok = np.zeros(4)
        logs[name] = []
        for g, b in pairs:
            G = sp.score_ids(sp.m.ids(["."] + g), split=True)
            B = sp.score_ids(sp.m.ids(["."] + b), split=True)
            ok[0] += (G[0] + G[1]).sum() > (B[0] + B[1]).sum()
            ok[1] += (G[0] + G[3]).sum() > (B[0] + B[3]).sum()
            ok[2] += (G[2] + G[1]).sum() > (B[2] + B[1]).sum()
            ok[3] += (G[2] + G[3]).sum() > (B[2] + B[3]).sum()
            logs[name].append((G[2] + G[3], B[2] + B[3]))
        fam[name] = ok / len(pairs)
    return np.mean(list(fam.values()), axis=0), fam, logs


WATCH = ("only_npi_licensor_present", "anaphor_number_agreement", "anaphor_gender_agreement", "npi_present_1", "npi_present_2", "principle_A_c_command")


def main():
    import argparse, pickle
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", type=int, default=400)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--D", type=int, default=8)
    ap.add_argument("--bits", type=int, default=22)
    ap.add_argument("--kbits", type=int, default=20)
    ap.add_argument("--see", type=int, default=15)
    ap.add_argument("--maxw", type=int, default=30000)
    ap.add_argument("--ksee", type=int, default=None)
    ap.add_argument("--a0", type=float, default=1.0)
    ap.add_argument("--fast", type=int, default=1)
    ap.add_argument("--small", type=float, default=0.0)
    ap.add_argument("--tie", type=int, default=0, help="weights shared by groups of kinds: 0 none, 1 = 64 groups, 2 = 64 and 16")
    ap.add_argument("--parts", type=int, default=3, help="1 = the word inside its kind, 2 = the kind, 3 = both")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--klr", type=float, default=0.1)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--exam", type=int, default=1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    fsym, starts, words = D_.full_stream()
    train, held = D_.split(fsym, starts)
    t0 = time.process_time()
    model = F.Fold(train, words, C=a.kinds, rules=None, log=lambda *x: None)
    t_count = time.process_time() - t0
    sp = Spotter(model, T=a.T, D=a.D, bits=a.bits, see=a.see, kbits=a.kbits, maxw=a.maxw, parts=a.parts, ksee=a.ksee, a0=a.a0, fast=bool(a.fast), small=a.small, tie=a.tie)
    print("counter: %d kinds, %.0f s of processor time | spotter may re-weigh %d words (%.1f%% of the text)" % (
        model.C, t_count, int((sp.slot >= 0).sum()), 100.0 * model.counts[:model.V][sp.slot >= 0].sum() / model.counts.sum()), flush=True)
    res = {"args": vars(a), "kinds": model.C, "count_seconds": t_count, "passes": []}
    for p in range(a.passes):
        n, b0, b1, k0, k1 = sp.learn(train, starts, lr=a.lr, klr=a.klr, step=a.step)
        print("pass %d: %d words | word inside its kind %.4f bits by the counter, %.4f by the spotter as it learned | kind %.4f, %.4f | %.0f s of processor time so far" % (
            p + 1, n, b0, b1, k0, k1, sp.seconds), flush=True)
        res["passes"].append([n, b0, b1, k0, k1, sp.seconds])
    import tests.many as M_
    base = M_.held_logs(model, held)
    mine = sp.held_logs(held)
    print("held-out text: %.4f bits per word by the counter, %.4f with the spotter" % (-base.mean(), -mine.mean()), flush=True)
    res["held"] = [float(-base.mean()), float(-mine.mean())]
    if a.exam:
        mean, fam, logs = exam(sp)
        print("open half: %.2f by the counter | spotter on the word %.2f | on the kind %.2f | on both %.2f (%+.2f)" % (
            100 * mean[0], 100 * mean[1], 100 * mean[2], 100 * mean[3], 100 * (mean[3] - mean[0])), flush=True)
        for f in WATCH:
            print("   %-32s %.1f -> %.1f" % (f, 100 * fam[f][0], 100 * fam[f][3]))
        moved = sorted(((100 * (fam[f][3] - fam[f][0]), f) for f in fam))
        print("   most lost: " + ", ".join("%s %+.1f" % (f, d) for d, f in moved[:6]))
        print("   most gained: " + ", ".join("%s %+.1f" % (f, d) for d, f in moved[-10:]))
        res["open_half"] = [100 * float(x) for x in mean]
        res["families"] = {f: [100 * float(x) for x in fam[f]] for f in fam}
        pickle.dump({"C": a.kinds, "kinds": model.C, "held": mine, "pairs": logs, "seconds": sp.seconds + t_count},
                    open(os.path.join(HERE, "runs", "spot_%d%s.pkl" % (model.C, a.tag)), "wb"))
    json.dump(res, open(os.path.join(HERE, "runs", "spot_%d%s.json" % (model.C, a.tag)), "w"), indent=1)
    return sp


if __name__ == "__main__":
    main()
