"""Folding: a pair of items that acts as one word becomes that word's kind.

The sentence is read left to right onto a stack. After each word, as
long as the two top items (A, B) have a rule A B -> Z, they are replaced
by one item of kind Z.

A rule is earned by prediction, with counts only. Take every place where
A, B are the top two items, with P below them and the next two words
N1, N2 after them. Compare two ways of guessing N1 and N2:
    unfolded:  from the pair (A, B) itself,
    folded:    from (P, Z), using what follows a single Z that stands on P.
If the folded guess is better in total (in bits), the pair is folded
into the best such Z. Nothing else decides what a phrase is.
"""
import os
import sys
import time
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEPTH = 24                    # items kept on the stack
NCTX = 4                      # items of context handed to the predictor


@njit(cache=True)
def push(stack, d, k, T, is_end):
    """Put a word of kind k on the stack and fold while a rule applies. Returns the new depth."""
    if is_end[k]:
        stack[0] = k
        return 1
    if d == DEPTH:
        for j in range(DEPTH - 1):
            stack[j] = stack[j + 1]
        d -= 1
    stack[d] = k
    d += 1
    while d >= 2:
        z = T[stack[d - 2], stack[d - 1]]
        if z < 0:
            break
        stack[d - 2] = z
        d -= 1
    return d


@njit(cache=True)
def fold_contexts(ks, T, is_end, ctx, dep):
    """For every position t: the top items of the stack before word t (oldest first,
    right-aligned in ctx[t]), and how many there are (dep[t])."""
    stack = np.zeros(DEPTH, dtype=np.int32)
    d = 0
    for t in range(len(ks)):
        m = min(d, NCTX)
        dep[t] = m
        for j in range(m):
            ctx[t, NCTX - m + j] = stack[d - m + j]
        d = push(stack, d, ks[t], T, is_end)


@njit(cache=True)
def count3(a, b, c, C1, C, out):
    for i in range(len(a)):
        out[a[i], b[i], c[i]] += 1.0


@njit(cache=True)
def logtab(S, alpha, beta):
    """L[P, N, Z] = log2 P(N | P, Z), smoothed towards P(N | Z). S[P, Z, N] are counts."""
    C1, C, _ = S.shape
    big = np.zeros((C, C))                   # [Z, N]
    for p in range(C1):
        for z in range(C):
            for n in range(C):
                big[z, n] += S[p, z, n]
    pb = np.zeros((C, C))
    for z in range(C):
        tot = big[z].sum()
        for n in range(C):
            pb[z, n] = (big[z, n] + beta / C) / (tot + beta)
    L = np.zeros((C1, C, C), dtype=np.float32)
    for p in range(C1):
        for z in range(C):
            tot = S[p, z].sum()
            for n in range(C):
                L[p, n, z] = np.log2((S[p, z, n] + alpha * pb[z, n]) / (tot + alpha))
    return L, pb


@njit(cache=True)
def gains(keys1, cnt1, keys2, cnt2, S1, S2, L1, L2, pb1, pb2, C1, C, alpha, T, minpair, theta, w2):
    """For every pair (A, B) seen at least minpair times and not yet a rule:
    the best Z and its gain in bits. Entries are sorted by key = ((A*C+B)*C1+P)*C+N."""
    newT = np.full((C, C), -1, dtype=np.int32)
    gain = np.zeros((C, C))
    npair = np.zeros((C, C))
    acc = np.zeros(C)
    i1, i2 = 0, 0
    n1, n2 = len(keys1), len(keys2)
    span = np.int64(C1) * np.int64(C)
    while i1 < n1:
        ab = keys1[i1] // span
        a = ab // C
        b = ab % C
        j1 = i1
        tot = 0.0
        while j1 < n1 and keys1[j1] // span == ab:
            tot += cnt1[j1]
            j1 += 1
        while i2 < n2 and keys2[i2] // span < ab:
            i2 += 1
        j2 = i2
        while j2 < n2 and keys2[j2] // span == ab:
            j2 += 1
        if tot >= minpair and T[a, b] < 0:
            for z in range(C):
                acc[z] = 0.0
            base = 0.0
            sab1 = S1[a, b].sum()
            sab2 = S2[a, b].sum()
            for e in range(i1, j1):
                r = keys1[e] % span
                p = r // C
                n = r % C
                c = cnt1[e]
                for z in range(C):
                    acc[z] += c * L1[p, n, z]
                # the pair's own guess, leaving this sighting out
                base += c * np.log2((max(S1[a, b, n] - 1.0, 0.0) + alpha * pb1[b, n]) / (max(sab1 - 1.0, 0.0) + alpha))
            for e in range(i2, j2):
                r = keys2[e] % span
                p = r // C
                n = r % C
                c = cnt2[e] * w2
                for z in range(C):
                    acc[z] += c * L2[p, n, z]
                base += c * np.log2((max(S2[a, b, n] - 1.0, 0.0) + alpha * pb2[b, n]) / (max(sab2 - 1.0, 0.0) + alpha))
            best = -1e300
            bz = -1
            for z in range(C):
                if acc[z] > best:
                    best = acc[z]
                    bz = z
            g = best - base
            gain[a, b] = g
            npair[a, b] = tot
            if g > theta * tot:
                newT[a, b] = bz
        i1 = j1
        i2 = j2
    return newT, gain, npair


def sorted_counts(a, b, p, n, C1, C):
    key = ((a.astype(np.int64) * C + b) * C1 + p) * C + n
    key.sort()
    u, c = np.unique(key, return_counts=True)
    return u, c.astype(np.float64)


def learn_round(ks, T, is_end, C, minpair=20, theta=0.0, alpha=5.0, beta=1.0, w2=1.0, log=print):
    """One round: fold the text with the rules so far, then look for new rules."""
    t0 = time.time()
    n = len(ks)
    ctx = np.full((n, NCTX), -1, dtype=np.int32)
    dep = np.zeros(n, dtype=np.int32)
    fold_contexts(ks, T, is_end, ctx, dep)
    C1 = C + 1                                 # kind C = "nothing below"
    ok = np.nonzero(dep[:-1] >= 1)[0]
    s1 = ctx[ok, NCTX - 1]
    s2 = np.where(dep[ok] >= 2, ctx[ok, NCTX - 2], C).astype(np.int32)
    s3 = np.where(dep[ok] >= 3, ctx[ok, NCTX - 3], C).astype(np.int32)
    f1 = ks[ok]
    f2 = ks[ok + 1]
    S1 = np.zeros((C1, C, C), dtype=np.float32)
    S2 = np.zeros((C1, C, C), dtype=np.float32)
    count3(s2, s1, f1, C1, C, S1)
    count3(s2, s1, f2, C1, C, S2)
    L1, pb1 = logtab(S1, alpha, beta)
    L2, pb2 = logtab(S2, alpha, beta)
    pair = s2 < C
    k1, c1 = sorted_counts(s2[pair], s1[pair], s3[pair], f1[pair], C1, C)
    k2, c2 = sorted_counts(s2[pair], s1[pair], s3[pair], f2[pair], C1, C)
    newT, gain, npair = gains(k1, c1, k2, c2, S1, S2, L1, L2, pb1, pb2, C1, C, alpha, T, minpair, theta, w2)
    added = int((newT >= 0).sum())
    covered = float(npair[newT >= 0].sum() / max(1, pair.sum()))
    items = float(dep.mean())
    log("  round: %d new rules, covering %.1f%% of the pairs on top of the stack; %.0f s" % (added, 100 * covered, time.time() - t0))
    return newT, gain, npair


def learn(ks, is_end, C, rounds=3, minpair=20, theta=0.0, log=print):
    T = np.full((C, C), -1, dtype=np.int32)
    info = []
    G = np.zeros((C, C))
    NP = np.zeros((C, C))
    for r in range(rounds):
        newT, gain, npair = learn_round(ks, T, is_end, C, minpair, theta, log=log)
        add = newT >= 0
        if add.sum() == 0:
            break
        T[add] = newT[add]
        G[add] = gain[add]
        NP[add] = npair[add]
        info.append({"round": r + 1, "new_rules": int(add.sum())})
    return T, G, NP, info


def names(words, kind, counts, C, per=3):
    out = []
    for k in range(C):
        mem = np.nonzero(kind == k)[0]
        mem = mem[np.argsort(-counts[mem])][:per]
        out.append("/".join(words[i] for i in mem))
    return out


def show(T, G, NP, nm, top=60):
    idx = np.argwhere(T >= 0)
    order = np.argsort(-G[idx[:, 0], idx[:, 1]])
    lines = []
    for o in order[:top]:
        a, b = idx[o]
        lines.append("%7.0f bits %7d times  [%s] [%s] -> [%s]" % (G[a, b], NP[a, b], nm[a], nm[b], nm[T[a, b]]))
    return "\n".join(lines)
