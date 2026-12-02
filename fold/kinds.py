"""Kinds: every word gets a kind from the company it keeps.

Words are grouped so that the kind of a word predicts the kind of the
next word as well as possible (the exchange algorithm of Kneser and Ney
1993 on the two-sided class bigram likelihood). Nothing is trained by
gradient: a word moves to the kind where the counts say it fits best.

A rare word (fewer than `minc` sightings) gets its kind from its ending
and from the few neighbours it was seen with.
"""
import os
import sys
import json
import time
import numpy as np
from numba import njit, prange

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


# ---------------------------------------------------------------- counts

def bigram_csr(a, b, n):
    """Counts of pairs (a[i], b[i]) as CSR over a: indptr, idx, cnt."""
    key = a.astype(np.int64) * n + b.astype(np.int64)
    key.sort()
    uniq, cnt = np.unique(key, return_counts=True)
    rows = (uniq // n).astype(np.int64)
    cols = (uniq % n).astype(np.int32)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, rows + 1, 1)
    np.cumsum(indptr, out=indptr)
    return indptr, cols, cnt.astype(np.float64)


@njit(cache=True)
def xlogx(x):
    return x * np.log(x) if x > 0.0 else 0.0


@njit(cache=True)
def class_tables(kind, C, sp, si, sc):
    Nc = np.zeros((C, C))
    for w in range(len(kind)):
        a = kind[w]
        for j in range(sp[w], sp[w + 1]):
            Nc[a, kind[si[j]]] += sc[j]
    return Nc


@njit(cache=True)
def objective(Nc):
    C = Nc.shape[0]
    tot = 0.0
    for a in range(C):
        l = 0.0
        for b in range(C):
            tot += xlogx(Nc[a, b])
            l += Nc[a, b]
        tot -= xlogx(l)
    for b in range(C):
        r = 0.0
        for a in range(C):
            r += Nc[a, b]
        tot -= xlogx(r)
    return tot


@njit(cache=True)
def sweep(kind, C, sp, si, sc, pp, pi, pc, Nc, Nl, Nr, order, frozen):
    """One pass of the exchange algorithm. Returns the number of words moved.

    The last kind is the bucket of rare words: no known word may move into it.
    """
    sl = np.zeros(C)
    sr = np.zeros(C)
    touched = np.zeros(C, dtype=np.int64)
    mark = np.zeros(C, dtype=np.bool_)
    moved = 0
    for oi in range(len(order)):
        w = order[oi]
        if frozen[w]:
            continue
        a = kind[w]
        nt = 0
        nww = 0.0
        tl = 0.0
        tr = 0.0
        for j in range(sp[w], sp[w + 1]):
            v = si[j]
            c = kind[v]
            if v == w:
                nww = sc[j]
            sl[c] += sc[j]
            tl += sc[j]
            if not mark[c]:
                mark[c] = True
                touched[nt] = c
                nt += 1
        for j in range(pp[w], pp[w + 1]):
            v = pi[j]
            c = kind[v]
            sr[c] += pc[j]
            tr += pc[j]
            if not mark[c]:
                mark[c] = True
                touched[nt] = c
                nt += 1
        if tl + tr == 0.0:
            continue
        # take w out of its kind
        for t in range(nt):
            c = touched[t]
            Nc[a, c] -= sl[c]
            Nc[c, a] -= sr[c]
        Nc[a, a] += nww
        Nl[a] -= tl
        Nr[a] -= tr
        sl[a] -= nww
        sr[a] -= nww
        best = -1e300
        bk = a
        for b in range(C - 1):
            d = 0.0
            for t in range(nt):
                c = touched[t]
                if c == b:
                    continue
                if sl[c] > 0.0:
                    x = Nc[b, c]
                    d += xlogx(x + sl[c]) - xlogx(x)
                if sr[c] > 0.0:
                    x = Nc[c, b]
                    d += xlogx(x + sr[c]) - xlogx(x)
            x = Nc[b, b]
            d += xlogx(x + sl[b] + sr[b] + nww) - xlogx(x)
            d -= xlogx(Nl[b] + tl) - xlogx(Nl[b])
            d -= xlogx(Nr[b] + tr) - xlogx(Nr[b])
            if d > best + 1e-9 or (b == a and d > best - 1e-9):
                best = d
                bk = b
        b = bk
        for t in range(nt):
            c = touched[t]
            if c != b:
                Nc[b, c] += sl[c]
                Nc[c, b] += sr[c]
        Nc[b, b] += sl[b] + sr[b] + nww
        Nl[b] += tl
        Nr[b] += tr
        kind[w] = b
        if b != a:
            moved += 1
        for t in range(nt):
            c = touched[t]
            sl[c] = 0.0
            sr[c] = 0.0
            mark[c] = False
        sl[a] = 0.0
        sr[a] = 0.0
    return moved


def candidates(kind, C, sp, si, sc, pp, pi, pc, Nc, Nl, Nr, K):
    """For every known word, the K kinds it most likely belongs to, by a cheap first look.

    Moving word w into kind b changes the likelihood, to first order, by
        sum_c after[w, c] * log N[b, c] + sum_c before[w, c] * log N[c, b]
        - after[w] * log N[b, .] - before[w] * log N[., b]
    which for all words and kinds at once is two matrix products. The exact change (the
    sweep's own rule) is then worked out only for these K kinds and the word's own.
    """
    from scipy.sparse import csr_matrix
    n = len(kind)
    A = csr_matrix((sc.astype(np.float32), kind[si], sp), shape=(n, C)).toarray()      # kinds after each word
    B = csr_matrix((pc.astype(np.float32), kind[pi], pp), shape=(n, C)).toarray()      # kinds before each word
    L = np.log(Nc + 1.0).astype(np.float32)
    S = A @ L.T
    S += B @ L
    S -= np.outer(A.sum(1), np.log(Nl + 1.0).astype(np.float32))
    S -= np.outer(B.sum(1), np.log(Nr + 1.0).astype(np.float32))
    S[:, C - 1] = -np.inf                                 # the bucket of rare words takes no known word
    return np.argpartition(-S, K - 1, axis=1)[:, :K].astype(np.int32)


@njit(cache=True)
def sweep_few(kind, C, sp, si, sc, pp, pi, pc, Nc, Nl, Nr, order, frozen, cand):
    """The exchange sweep, with the exact change worked out only for each word's candidate
    kinds (cand[w]) and its own kind. Returns the number of words moved."""
    sl = np.zeros(C)
    sr = np.zeros(C)
    touched = np.zeros(C, dtype=np.int64)
    mark = np.zeros(C, dtype=np.bool_)
    K = cand.shape[1]
    moved = 0
    for oi in range(len(order)):
        w = order[oi]
        if frozen[w]:
            continue
        a = kind[w]
        nt = 0
        nww = 0.0
        tl = 0.0
        tr = 0.0
        for j in range(sp[w], sp[w + 1]):
            v = si[j]
            c = kind[v]
            if v == w:
                nww = sc[j]
            sl[c] += sc[j]
            tl += sc[j]
            if not mark[c]:
                mark[c] = True
                touched[nt] = c
                nt += 1
        for j in range(pp[w], pp[w + 1]):
            v = pi[j]
            c = kind[v]
            sr[c] += pc[j]
            tr += pc[j]
            if not mark[c]:
                mark[c] = True
                touched[nt] = c
                nt += 1
        if tl + tr == 0.0:
            continue
        for t in range(nt):
            c = touched[t]
            Nc[a, c] -= sl[c]
            Nc[c, a] -= sr[c]
        Nc[a, a] += nww
        Nl[a] -= tl
        Nr[a] -= tr
        sl[a] -= nww
        sr[a] -= nww
        best = -1e300
        bk = a
        for q in range(K + 1):
            b = a if q == K else cand[w, q]
            if b == C - 1 or (q < K and b == a):
                continue
            d = 0.0
            for t in range(nt):
                c = touched[t]
                if c == b:
                    continue
                if sl[c] > 0.0:
                    x = Nc[b, c]
                    d += xlogx(x + sl[c]) - xlogx(x)
                if sr[c] > 0.0:
                    x = Nc[c, b]
                    d += xlogx(x + sr[c]) - xlogx(x)
            x = Nc[b, b]
            d += xlogx(x + sl[b] + sr[b] + nww) - xlogx(x)
            d -= xlogx(Nl[b] + tl) - xlogx(Nl[b])
            d -= xlogx(Nr[b] + tr) - xlogx(Nr[b])
            if d > best + 1e-9 or (b == a and d > best - 1e-9):
                best = d
                bk = b
        b = bk
        for t in range(nt):
            c = touched[t]
            if c != b:
                Nc[b, c] += sl[c]
                Nc[c, b] += sr[c]
        Nc[b, b] += sl[b] + sr[b] + nww
        Nl[b] += tl
        Nr[b] += tr
        kind[w] = b
        if b != a:
            moved += 1
        for t in range(nt):
            c = touched[t]
            sl[c] = 0.0
            sr[c] = 0.0
            mark[c] = False
        sl[a] = 0.0
        sr[a] = 0.0
    return moved


# ---------------------------------------------------------------- the sweep on all cores
# A word's best kind is worked out without touching the tables, so many words can be worked
# on at once, each as if it alone moved. The moves are then made one at a time, and each is
# made only if it still helps with the tables as they stand, so the measure never goes down.

@njit(cache=True)
def company(w, kind, sp, si, sc, pp, pi, pc, sl, sr, touched, mark):
    """The kinds after (sl) and before (sr) word w, without its pairs with itself (nww)."""
    a = kind[w]
    nt = 0
    nww = 0.0
    tl = 0.0
    tr = 0.0
    for j in range(sp[w], sp[w + 1]):
        v = si[j]
        c = kind[v]
        if v == w:
            nww = sc[j]
        sl[c] += sc[j]
        tl += sc[j]
        if not mark[c]:
            mark[c] = True
            touched[nt] = c
            nt += 1
    for j in range(pp[w], pp[w + 1]):
        c = kind[pi[j]]
        sr[c] += pc[j]
        tr += pc[j]
        if not mark[c]:
            mark[c] = True
            touched[nt] = c
            nt += 1
    sl[a] -= nww
    sr[a] -= nww
    return nt, nww, tl, tr


@njit(cache=True)
def gain(b, a, Nc, Nl, Nr, sl, sr, touched, nt, nww, tl, tr):
    """What the measure gains when w, taken out of its kind a, is put into kind b. The
    tables still hold w in a; what they would say without it is worked out on the way."""
    d = 0.0
    for t in range(nt):
        c = touched[t]
        if c == b:
            continue
        if sl[c] > 0.0:
            if b == a:
                x = Nc[a, c] - sl[c]
            elif c == a:
                x = Nc[b, a] - sr[b]
            else:
                x = Nc[b, c]
            d += xlogx(x + sl[c]) - xlogx(x)
        if sr[c] > 0.0:
            if b == a:
                x = Nc[c, a] - sr[c]
            elif c == a:
                x = Nc[a, b] - sl[b]
            else:
                x = Nc[c, b]
            d += xlogx(x + sr[c]) - xlogx(x)
    if b == a:
        x = Nc[a, a] - sl[a] - sr[a] - nww
        nl = Nl[a] - tl
        nr = Nr[a] - tr
    else:
        x = Nc[b, b]
        nl = Nl[b]
        nr = Nr[b]
    d += xlogx(x + sl[b] + sr[b] + nww) - xlogx(x)
    d -= xlogx(nl + tl) - xlogx(nl)
    d -= xlogx(nr + tr) - xlogx(nr)
    return d


@njit(cache=True)
def ready(Nc, Nl, Nr):
    """What `gain_to` reads in place of working it out. Q[b, c] holds side by side the two
    entries a move into kind b needs at kind c, and their x log x: Nc[b, c], Nc[c, b],
    xlogx(Nc[b, c]), xlogx(Nc[c, b]). M[b] holds the totals of b and their x log x."""
    C = Nc.shape[0]
    Q = np.empty((C, C, 4))
    M = np.empty((C, 4))
    for i in range(C):
        M[i, 0] = Nl[i]
        M[i, 1] = xlogx(Nl[i])
        M[i, 2] = Nr[i]
        M[i, 3] = xlogx(Nr[i])
        for j in range(C):
            v = Nc[i, j]
            x = xlogx(v)
            Q[i, j, 0] = v
            Q[j, i, 1] = v
            Q[i, j, 2] = x
            Q[j, i, 3] = x
    return Q, M


@njit(cache=True)
def keep(Nc, Q, i, j):
    """Entry (i, j) changed: copy it into Q."""
    v = Nc[i, j]
    x = xlogx(v)
    Q[i, j, 0] = v
    Q[j, i, 1] = v
    Q[i, j, 2] = x
    Q[j, i, 3] = x


@njit(cache=True)
def gain_to(b, a, Q, M, sl, sr, touched, nt, nww, tl, tr):
    """gain(b, ...) for a kind b that is not the word's own: the same number to the last bit.
    The x log x of what the tables hold is read, not worked out, and all that is needed at
    one kind lies in one place in memory."""
    d = 0.0
    q = Q[b]
    for t in range(nt):
        c = touched[t]
        if c == b:
            continue
        s = sl[c]
        if s > 0.0:
            if c == a:
                x = q[a, 0] - sr[b]
                d += xlogx(x + s) - xlogx(x)
            else:
                d += xlogx(q[c, 0] + s) - q[c, 2]
        s = sr[c]
        if s > 0.0:
            if c == a:
                x = q[a, 1] - sl[b]
                d += xlogx(x + s) - xlogx(x)
            else:
                d += xlogx(q[c, 1] + s) - q[c, 3]
    d += xlogx(q[b, 0] + sl[b] + sr[b] + nww) - q[b, 2]
    d -= xlogx(M[b, 0] + tl) - M[b, 1]
    d -= xlogx(M[b, 2] + tr) - M[b, 3]
    return d


@njit(cache=True)
def forget(sl, sr, touched, mark, nt, a):
    for t in range(nt):
        c = touched[t]
        sl[c] = 0.0
        sr[c] = 0.0
        mark[c] = False
    sl[a] = 0.0
    sr[a] = 0.0


@njit(parallel=True, cache=True)
def propose(kind, C, sp, si, sc, pp, pi, pc, Nc, Nl, Nr, cand, lo, hi, out, T, Q, M):
    """out[w - lo] = the best kind for word w among its candidates and its own, for words
    lo..hi-1, on T threads. Nothing is changed. Q, M: see `ready`."""
    K = cand.shape[1]
    for th in prange(T):
        sl = np.zeros(C)
        sr = np.zeros(C)
        touched = np.zeros(C, dtype=np.int64)
        mark = np.zeros(C, dtype=np.bool_)
        for w in range(lo + th, hi, T):
            a = kind[w]
            out[w - lo] = a
            nt, nww, tl, tr = company(w, kind, sp, si, sc, pp, pi, pc, sl, sr, touched, mark)
            if tl + tr > 0.0:
                best = -1e300
                bk = a
                for q in range(K + 1):
                    b = a if q == K else cand[w, q]
                    if b == C - 1 or (q < K and b == a):
                        continue
                    if b == a:
                        d = gain(b, a, Nc, Nl, Nr, sl, sr, touched, nt, nww, tl, tr)
                    else:
                        d = gain_to(b, a, Q, M, sl, sr, touched, nt, nww, tl, tr)
                    if d > best + 1e-9 or (b == a and d > best - 1e-9):
                        best = d
                        bk = b
                out[w - lo] = bk
            forget(sl, sr, touched, mark, nt, a)


@njit(cache=True)
def settle(kind, C, sp, si, sc, pp, pi, pc, Nc, Nl, Nr, lo, hi, out, Q, M):
    """Make the proposed moves one at a time, each only if it still helps. Returns the number
    made. Every entry a move changes is copied into Q and M (see `ready`)."""
    sl = np.zeros(C)
    sr = np.zeros(C)
    touched = np.zeros(C, dtype=np.int64)
    mark = np.zeros(C, dtype=np.bool_)
    moved = 0
    for w in range(lo, hi):
        b = out[w - lo]
        a = kind[w]
        if b == a:
            continue
        nt, nww, tl, tr = company(w, kind, sp, si, sc, pp, pi, pc, sl, sr, touched, mark)
        if gain(b, a, Nc, Nl, Nr, sl, sr, touched, nt, nww, tl, tr) > gain(a, a, Nc, Nl, Nr, sl, sr, touched, nt, nww, tl, tr) + 1e-9:
            for t in range(nt):
                c = touched[t]
                Nc[a, c] -= sl[c]
                Nc[c, a] -= sr[c]
            Nc[a, a] -= nww                       # sl[a] and sr[a] hold no pairs of w with itself
            Nl[a] -= tl
            Nr[a] -= tr
            for t in range(nt):
                c = touched[t]
                if c != b:
                    Nc[b, c] += sl[c]
                    Nc[c, b] += sr[c]
            Nc[b, b] += sl[b] + sr[b] + nww
            Nl[b] += tl
            Nr[b] += tr
            kind[w] = b
            moved += 1
            for t in range(nt + 2):                # the rows and columns of a and b, at every kind touched and at a and b
                c = touched[t] if t < nt else (a if t == nt else b)
                keep(Nc, Q, a, c)
                keep(Nc, Q, c, a)
                keep(Nc, Q, b, c)
                keep(Nc, Q, c, b)
            for c in (a, b):
                M[c, 0] = Nl[c]
                M[c, 1] = xlogx(Nl[c])
                M[c, 2] = Nr[c]
                M[c, 3] = xlogx(Nr[c])
        forget(sl, sr, touched, mark, nt, a)
    return moved


def sweep_all(kind, C, sp, si, sc, pp, pi, pc, Nc, Nl, Nr, n_known, cand, T, head=2048, small=64, big=2048):
    """One pass on T threads. The commonest words (the first `head`) go in small groups,
    because a move among them changes much for the others; the rest in big ones."""
    out = np.zeros(big, dtype=np.int32)
    Q, M = ready(Nc, Nl, Nr)
    moved = 0
    lo = 0
    while lo < n_known:
        hi = min(n_known, lo + (small if lo < head else big))
        propose(kind, C, sp, si, sc, pp, pi, pc, Nc, Nl, Nr, cand, lo, hi, out, T, Q, M)
        moved += settle(kind, C, sp, si, sc, pp, pi, pc, Nc, Nl, Nr, lo, hi, out, Q, M)
        lo = hi
    return moved


# ---------------------------------------------------------------- first guess

def first_guess(m, n_known, C, singles, sp, si, sc, pp, pi, pc, seed=0):
    """Top `singles` words alone; the rest by k-means on what stands next to them."""
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD
    from sklearn.cluster import MiniBatchKMeans
    n = n_known + 1
    ctx = 2000
    S = csr_matrix((sc, si, sp), shape=(n, n))[:, :ctx]
    P = csr_matrix((pc, pi, pp), shape=(n, n))[:, :ctx]
    from scipy.sparse import hstack
    X = hstack([S, P]).tocsr().astype(np.float64)
    row = np.asarray(X.sum(1)).ravel()
    row[row == 0] = 1.0
    X = X.multiply(1.0 / row[:, None]).tocsr()
    X.data = np.sqrt(X.data)
    Z = TruncatedSVD(64, random_state=seed).fit_transform(X)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    kind = np.zeros(n, dtype=np.int32)
    kind[:singles] = np.arange(singles)
    km = MiniBatchKMeans(C - singles - 1, random_state=seed, n_init=3, batch_size=4096)
    kind[singles:n_known] = singles + km.fit_predict(Z[singles:n_known])
    kind[n_known] = C - 1                    # the bucket of rare words, for now
    return kind


# ---------------------------------------------------------------- rare words

def endings(word):
    """Features of a spelling: its last 1 to 4 letters, plus a few shapes."""
    out = []
    if any(ch.isdigit() for ch in word):
        out.append("#digit")
    if "'" in word:
        out.append("#apos:" + word[word.rindex("'"):])
    if "-" in word:
        out.append("#hyphen")
    for l in (4, 3, 2, 1):
        if len(word) > l:
            out.append("%d:%s" % (l, word[-l:]))
    return out


class Endings:
    """P(kind | ending) from the less common known words, longest ending first with back-off."""

    def __init__(self, words, kind, counts, C, lo=1, hi=400):
        self.C = C
        self.tab = {}
        base = np.zeros(C)
        for w, k, c in zip(words, kind, counts):
            if lo <= c <= hi and k >= 0:
                base[k] += 1.0
                for e in endings(w):
                    t = self.tab.get(e)
                    if t is None:
                        t = self.tab[e] = np.zeros(C)
                    t[k] += 1.0
        self.base = (base + 0.01) / (base.sum() + 0.01 * C)

    def logp(self, word):
        """log P(kind | spelling): each ending, shortest first, smooths the next longer one."""
        p = self.base
        for e in reversed(endings(word)):
            t = self.tab.get(e)
            if t is not None:
                n = t.sum()
                p = (t + 4.0 * p) / (n + 4.0)
        return np.log(p)


def rare_kinds(full, train, kt, words, end, logL, logR, Ck, rows=50_000):
    """The kind of every rare spelling (full[w] < 0), from its ending and its neighbours: the
    same rule as the loop in learn, worked out for all rare spellings at once."""
    from scipy.sparse import csr_matrix
    rare = np.nonzero(full < 0)[0]
    R = len(rare)
    if R == 0:
        return
    rid = np.full(len(full), -1, dtype=np.int64)
    rid[rare] = np.arange(R)
    pos = np.nonzero(kt[1:-1] < 0)[0] + 1                 # rare words that have a word on both sides
    r = rid[train[pos]]
    a = kt[pos - 1]
    b = kt[pos + 1]
    before = csr_matrix((np.ones(int((a >= 0).sum())), (r[a >= 0], a[a >= 0])), shape=(R, Ck))
    after = csr_matrix((np.ones(int((b >= 0).sum())), (r[b >= 0], b[b >= 0])), shape=(R, Ck))
    # what the ending says: spellings with the same endings share one answer
    seen = {}
    eid = np.empty(R, dtype=np.int64)
    rowsE = []
    for j, w in enumerate(rare):
        key = tuple(endings(words[w]))
        i = seen.get(key)
        if i is None:
            i = seen[key] = len(rowsE)
            rowsE.append(end.logp(words[w]))
        eid[j] = i
    E = np.array(rowsE)
    LT = np.ascontiguousarray(logL.T)
    RT = np.ascontiguousarray(logR.T)
    for s in range(0, R, rows):
        lp = E[eid[s:s + rows]] + 0.5 * (before[s:s + rows] @ LT + after[s:s + rows] @ RT)   # neighbours of one word are not independent: half weight
        full[rare[s:s + rows]] = np.argmax(lp, axis=1)


# ---------------------------------------------------------------- the whole thing

def learn(train, words, C=400, minc=10, singles=None, sweeps=8, seed=0, log=print, few=0, threads=0, late=0, early=2):
    """Returns kind (one per spelling in `words`), and a dict of what was measured.

    few > 0: each sweep tries only the `few` likeliest kinds for a word (see candidates);
    late > 0: after the first `early` sweeps only the `late` likeliest (by then few words move).
    threads > 0 (with few): the sweep runs on that many threads (see sweep_all)."""
    t0 = time.time()
    V = len(words)
    if singles is None:
        singles = (3 * C) // 8
    counts = np.bincount(train, minlength=V).astype(np.int64)
    order_by_count = np.argsort(-counts, kind="stable")
    n_known = int((counts >= minc).sum())
    m = np.full(V, n_known, dtype=np.int32)          # known index, or the rare bucket
    m[order_by_count[:n_known]] = np.arange(n_known)
    t = m[train]
    n = n_known + 1
    sp, si, sc = bigram_csr(t[:-1], t[1:], n)
    pp, pi, pc = bigram_csr(t[1:], t[:-1], n)
    log("  %d known words (seen %d times or more), %d distinct pairs, %.0f s" % (n_known, minc, len(si), time.time() - t0))
    kind = first_guess(m, n_known, C, singles, sp, si, sc, pp, pi, pc, seed)
    Nc = class_tables(kind, C, sp, si, sc)
    Nl = Nc.sum(1).copy()
    Nr = Nc.sum(0).copy()
    N = Nc.sum()
    frozen = np.zeros(n, dtype=np.bool_)
    frozen[n_known] = True
    order = np.arange(n_known, dtype=np.int64)
    info = {"known": n_known, "sweeps": []}
    log("  first guess: %.4f bits of company per word, %.0f s" % ((objective(Nc) + xlogx(N)) / N / np.log(2), time.time() - t0))
    for s in range(sweeps):
        if few > 0:
            cand = candidates(kind, C, sp, si, sc, pp, pi, pc, Nc, Nl, Nr, late if (late and s >= early) else few)
            if threads > 0:
                moved = sweep_all(kind, C, sp, si, sc, pp, pi, pc, Nc, Nl, Nr, n_known, cand, threads)
            else:
                moved = sweep_few(kind, C, sp, si, sc, pp, pi, pc, Nc, Nl, Nr, order, frozen, cand)
        else:
            moved = sweep(kind, C, sp, si, sc, pp, pi, pc, Nc, Nl, Nr, order, frozen)
        mi = (objective(Nc) + xlogx(N)) / N / np.log(2)
        info["sweeps"].append({"moved": int(moved), "bits": float(mi)})
        log("  sweep %d: %d words moved, %.4f bits, %.0f s" % (s + 1, moved, mi, time.time() - t0))
        if moved < n_known // 200:
            break
    # rare words: ending, then the neighbours they were seen with
    full = np.full(V, -1, dtype=np.int32)
    full[order_by_count[:n_known]] = kind[:n_known]
    known_words = [words[i] for i in order_by_count[:n_known]]
    end = Endings(known_words, kind[:n_known], counts[order_by_count[:n_known]], C - 1)
    # company of each rare spelling: counts of the kinds before and after it
    kt = full[train]                                   # -1 at rare words
    Ck = C - 1
    logR = np.log((Nc[:Ck, :Ck] + 0.5) / (Nc[:Ck, :Ck].sum(1, keepdims=True) + 0.5 * Ck))   # P(next kind | kind)
    logL = np.log((Nc[:Ck, :Ck].T + 0.5) / (Nc[:Ck, :Ck].sum(0)[:, None] + 0.5 * Ck))       # P(previous kind | kind)
    if few > 0:
        rare_kinds(full, train, kt, words, end, logL, logR, Ck)
    else:
        rare_pos = np.nonzero(kt < 0)[0]
        rare_pos = rare_pos[(rare_pos > 0) & (rare_pos < len(train) - 1)]
        evid = {}
        for p in rare_pos:
            w = int(train[p])
            e = evid.get(w)
            if e is None:
                e = evid[w] = np.zeros(Ck)
            a, b = kt[p - 1], kt[p + 1]
            if a >= 0:
                e += logL[:, a]
            if b >= 0:
                e += logR[:, b]
        for w in range(V):
            if full[w] >= 0:
                continue
            lp = end.logp(words[w])
            e = evid.get(w)
            if e is not None:
                lp = lp + 0.5 * e                          # neighbours of one word are not independent: half weight
            full[w] = int(np.argmax(lp))
    info["seconds"] = time.time() - t0
    info["C"] = C - 1
    log("  kinds for all %d spellings, %.0f s" % (V, time.time() - t0))
    return full, end, info


def show(words, kind, counts, top=40, per=14):
    C = int(kind.max()) + 1
    size = np.bincount(kind, weights=counts, minlength=C)
    out = []
    for k in np.argsort(-size)[:top]:
        mem = np.nonzero(kind == k)[0]
        mem = mem[np.argsort(-counts[mem])][:per]
        out.append("%4d %8d  %s" % (k, size[k], " ".join(words[i] for i in mem)))
    return "\n".join(out)


if __name__ == "__main__":
    import data as D
    fsym, starts, words = D.full_stream()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    C = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    train, held = D.split(fsym, starts, n)
    kind, end, info = learn(train, words, C=C)
    counts = np.bincount(train, minlength=len(words))
    tag = "%dk_C%d" % (len(train) // 1000, C)
    np.save(os.path.join(D.DATA, "kinds_%s.npy" % tag), kind)
    json.dump(info, open(os.path.join(HERE, "runs", "kinds_%s.json" % tag), "w"), indent=1)
    print(show(words, kind, counts, top=400, per=16))
    for w in ("casseroles", "casserole", "kayla", "cashiers", "disgust", "disgusts", "herself", "blargs", "wugging", "glorped"):
        i = words.index(w) if w in words else -1
        if i >= 0:
            print("%-12s seen %6d times, kind %d" % (w, counts[i], kind[i]))
        else:
            print("%-12s never seen, kind by ending %d" % (w, int(np.argmax(end.logp(w)))))


# ---------------------------------------------------------------- coarse kinds
# For an item far back in the context a fine kind is too sharp a key: the
# counts get thin. Kinds are therefore also grouped into fewer, coarser
# kinds, by what they say about the words after them (same exchange
# algorithm, one-sided).

@njit(cache=True)
def coarse_sweep(grp, S, F, M, Mt):
    """F[a, :] = what follows kind a (counts); M[s, :] = sum over group s; Mt[s] = its total."""
    C, W = F.shape
    moved = 0
    for a in range(C):
        na = F[a].sum()
        if na == 0.0:
            continue
        s0 = grp[a]
        for b in range(W):
            M[s0, b] -= F[a, b]
        Mt[s0] -= na
        best = -1e300
        bs = s0
        for s in range(S):
            d = 0.0
            for b in range(W):
                f = F[a, b]
                if f > 0.0:
                    x = M[s, b]
                    d += xlogx(x + f) - xlogx(x)
            d -= xlogx(Mt[s] + na) - xlogx(Mt[s])
            if d > best + 1e-9 or (s == s0 and d > best - 1e-9):
                best = d
                bs = s
        for b in range(W):
            M[bs, b] += F[a, b]
        Mt[bs] += na
        grp[a] = bs
        if bs != s0:
            moved += 1
    return moved


def coarsen(ks, C, S, seed=0, sweeps=30):
    """Group the C kinds into S coarse kinds by what follows them 1 and 2 words later."""
    from sklearn.cluster import KMeans
    F = np.zeros((C, 2 * C))
    np.add.at(F, (ks[:-1], ks[1:]), 1.0)
    np.add.at(F, (ks[:-2], C + ks[2:]), 1.0)
    P = np.sqrt(F / np.maximum(F.sum(1, keepdims=True), 1.0))
    grp = KMeans(S, random_state=seed, n_init=4).fit_predict(P).astype(np.int32)
    M = np.zeros((S, 2 * C))
    np.add.at(M, grp, F)
    Mt = M.sum(1).copy()
    for s in range(sweeps):
        if coarse_sweep(grp, S, F, M, Mt) == 0:
            break
    return grp
