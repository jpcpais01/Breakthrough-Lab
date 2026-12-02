"""Folding: a pair of items that acts as one becomes one item.

The sentence is read left to right onto a stack. After each word, as
long as the two top items (A, B) have a rule A B -> Z, they are replaced
by one item Z. A sentence end empties the stack. Z is either B (the left
item was only a companion of B: "the dog" is a kind of "dog") or A with
a mark (A has taken B in: "near the house" is "near" with its object).

This file holds the stack and what it shows the predictor. How rules are
earned is in search.py.
"""
import time
import numpy as np
from numba import njit

DEPTH = 32                    # items kept on the stack
XMAX = 5                      # top items shown to the predictor
HY = XMAX                     # X[t, HY + j] = item j of the stack "beside the last word"
RW = 2 * XMAX                 # X[t, RW + j] = the plain word j back (no folding), within the sentence
WIDTH = 1 + 3 * XMAX + 2      # what the predictor is shown at each word (see show)
SH = WIDTH - 2                # X[t, SH] = how many of the nearest items the plain words and the stack beside the last word share
SP = WIDTH - 1                # X[t, SP] = how many nearest items the plain words and the stack itself share


@njit(cache=True)
def show(stack, plain, pos, d, ks, t, lo, is_end, none, row):
    """What the predictor is shown just before word t.

    row[0]        kind of the last word
    row[1..]      the stack from the top (folded reading, phrases as single items)
    row[HY+1..]   the stack beside the last word: the same, without the top item when the top
                  item is the last word itself or a phrase of the same kind
    row[RW+1..]   the plain words before t, nearest first, back to the sentence end
    row[SH]       how many nearest items the plain reading (last word, RW+2, RW+3, ...) and the
                  stack beside the last word (last word, HY+1, HY+2, ...) have in common:
                  1 = only the last word, XMAX = nothing in sight is folded
    row[SP]       the same for the plain reading and the stack itself (1, 2, 3 ...): 0 = nothing
    """
    last = ks[t - 1] if t > lo else none
    row[0] = last
    for j in range(1, XMAX + 1):
        row[j] = stack[d - j] if j <= d else none
    skip = 1 if (d >= 1 and stack[d - 1] == last) else 0
    for j in range(1, XMAX + 1):
        jj = j + skip
        row[HY + j] = stack[d - jj] if jj <= d else none
    stop = False
    for j in range(1, XMAX + 1):
        p = t - j
        if stop or p < lo:
            row[RW + j] = none
        else:
            row[RW + j] = ks[p]
            if is_end[ks[p]]:
                stop = True
    m = 1
    if d >= 1 and plain[d - 1]:
        # the top item is the last word itself: the readings agree as far as plain words follow one another
        for j in range(1, XMAX):
            i = d - 1 - j
            if i >= 0:
                if plain[i] and pos[i] == t - 1 - j:
                    m += 1
                else:
                    break
            else:
                m = XMAX                         # the sentence starts here: nothing more to differ on
                break
    elif d == 0:
        m = XMAX
    row[SH] = m
    # the stack itself against the plain words: a folded top item shares nothing with the plain
    # words, unless it is a phrase of the last word's own kind (then: the last word)
    if d >= 1 and not plain[d - 1]:
        row[SP] = 1 if stack[d - 1] == last else 0
    else:
        row[SP] = m


@njit(cache=True)
def tops(ks, T, is_end, none, X):
    """X[t] = what the predictor is shown just before word t (see show)."""
    NI = T.shape[0]
    stack = np.zeros(DEPTH, dtype=np.int32)
    plain = np.zeros(DEPTH, dtype=np.bool_)
    pos = np.zeros(DEPTH, dtype=np.int64)
    d = 0
    for t in range(len(ks)):
        show(stack, plain, pos, d, ks, t, 0, is_end, none, X[t])
        k = ks[t]
        if is_end[k]:
            stack[0] = k
            plain[0] = True
            pos[0] = t
            d = 1
            continue
        if d == DEPTH:
            for j in range(DEPTH - 1):
                stack[j] = stack[j + 1]
                plain[j] = plain[j + 1]
                pos[j] = pos[j + 1]
            d -= 1
        stack[d] = k
        plain[d] = True
        pos[d] = t
        d += 1
        while d >= 2:
            z = T[stack[d - 2], stack[d - 1]]
            if z < 0:
                break
            stack[d - 2] = z
            plain[d - 2] = False
            pos[d - 2] = t
            d -= 1


def names(words, kind, counts, C, per=3):
    out = []
    for k in range(C):
        mem = np.nonzero(kind[:len(counts)] == k)[0]
        mem = mem[np.argsort(-counts[mem])][:per]
        out.append("/".join(words[i] for i in mem))
    return out


def show_rules(T, G, NP, nm, top=60, R=None):
    idx = np.argwhere(T >= 0)
    order = np.argsort(-G[idx[:, 0], idx[:, 1]])
    lines = []
    for o in order[:top]:
        a, b = idx[o]
        z = T[a, b]
        how = "drops the left" if z == b else ("drops the right" if z == a else ("takes in" if z == a + len(nm) // 2 else "new"))
        lines.append("%7.0f bits %7d times %s [%s] [%s] -> [%s]  (%s)" % (
            G[a, b], NP[a, b], "" if R is None else "r%d" % R[a, b], nm[a], nm[b], nm[z], how))
    return "\n".join(lines)


@njit(cache=True)
def tops_who(ks, T, is_end, none, X, W):
    """As tops, and W[t, j] = the rule (A * NI + B) that made stack item j (j = 1..XMAX), or -1."""
    NI = T.shape[0]
    stack = np.zeros(DEPTH, dtype=np.int32)
    plain = np.zeros(DEPTH, dtype=np.bool_)
    pos = np.zeros(DEPTH, dtype=np.int64)
    who = np.full(DEPTH, -1, dtype=np.int32)
    d = 0
    for t in range(len(ks)):
        show(stack, plain, pos, d, ks, t, 0, is_end, none, X[t])
        for j in range(1, XMAX + 1):
            W[t, j] = who[d - j] if j <= d else -1
        k = ks[t]
        if is_end[k]:
            stack[0] = k
            plain[0] = True
            pos[0] = t
            who[0] = -1
            d = 1
            continue
        if d == DEPTH:
            for j in range(DEPTH - 1):
                stack[j] = stack[j + 1]
                plain[j] = plain[j + 1]
                pos[j] = pos[j + 1]
                who[j] = who[j + 1]
            d -= 1
        stack[d] = k
        plain[d] = True
        pos[d] = t
        who[d] = -1
        d += 1
        while d >= 2:
            a = stack[d - 2]
            b = stack[d - 1]
            z = T[a, b]
            if z < 0:
                break
            stack[d - 2] = z
            plain[d - 2] = False
            pos[d - 2] = t
            who[d - 2] = a * NI + b
            d -= 1


@njit(cache=True)
def charge(W, delta, start, end, step, slots, score, used):
    """Give each place's gain (bits, both readings against the plain one) to the rule that made
    the nearest folded item in sight. delta[j] belongs to word start + j * step."""
    j = 0
    for t in range(start, end, step):
        for s in range(1, slots + 1):
            r = W[t, s]
            if r >= 0:
                score[r] += delta[j]
                used[r] += 1.0
                break
        j += 1
