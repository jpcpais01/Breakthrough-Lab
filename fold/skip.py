"""Which kind comes next, from counts over the last few items.

The neighbour (item 1 back) is the main witness. Every item further back
(2 to J back) adds what it knows *given the neighbour*:

    P(k | x1 .. xJ)  is proportional to  P(k | x1) * prod_j  P(k | x1, xj) / P(k | x1)

Each factor is a count ratio. Where the pair (x1, xj) has been seen
often, its own counts speak; where it has not, the factor falls back to
what xj says on its own, P(k | xj at distance j) / P(k). So "those" two
back still asks for a plural noun when the adjective in between is new.

Items beyond the last sentence end do not exist (kind C, "nothing").
"""
import numpy as np
from numba import njit

J = 6                           # items of context


@njit(cache=True)
def context(ks, t, lo, is_end, C, x):
    """x[j-1] = kind j back from position t, or C beyond a sentence end or before lo."""
    stop = False
    for j in range(1, J + 1):
        p = t - j
        if stop or p < lo:
            x[j - 1] = C
        else:
            x[j - 1] = ks[p]
            if is_end[ks[p]]:
                stop = True


@njit(cache=True)
def count(ks, is_end, C, B, T, start, end):
    """B[j-1, xj, k] pair counts at distance j; T[j-2, x1, xj, k] triple counts for j >= 2."""
    x = np.zeros(J, dtype=np.int32)
    for t in range(start, end):
        context(ks, t, 0, is_end, C, x)
        k = ks[t]
        for j in range(J):
            B[j, x[j], k] += 1.0
        for j in range(1, J):
            T[j - 1, x[0], x[j], k] += 1.0


@njit(cache=True)
def ratios(B, beta):
    """R[j, xj, k] = P(k | xj at distance j+1) / P(k), smoothed; and P1[x1, k] = P(k | x1)."""
    Jn, C1, C = B.shape
    uni = B[0].sum(axis=0)
    uni = (uni + 1.0) / (uni.sum() + C)
    R = np.zeros((Jn, C1, C), dtype=np.float32)
    P1 = np.zeros((C1, C), dtype=np.float32)
    for j in range(Jn):
        for a in range(C1):
            tot = B[j, a].sum()
            for k in range(C):
                p = (B[j, a, k] + beta * uni[k]) / (tot + beta)
                R[j, a, k] = p / uni[k]
                if j == 0:
                    P1[a, k] = p
    return R, P1, uni


@njit(cache=True)
def predict(x, P1, R, T, Tn, mu, C, out, use):
    """out[k] = P(k | x). Tn[j-2, x1, xj] = total of T[j-2, x1, xj, :]. use = how many items."""
    x1 = x[0]
    s = 0.0
    for k in range(C):
        out[k] = P1[x1, k]
    q = np.empty(C)
    for j in range(1, use):
        xj = x[j]
        n = Tn[j - 1, x1, xj]
        z = 0.0
        for k in range(C):
            q[k] = P1[x1, k] * R[j, xj, k]
            z += q[k]
        for k in range(C):
            pj = (T[j - 1, x1, xj, k] + mu * q[k] / z) / (n + mu)
            out[k] *= pj / P1[x1, k]
    for k in range(C):
        s += out[k]
    for k in range(C):
        out[k] /= s


@njit(cache=True)
def bits(ks, is_end, C, P1, R, T, Tn, mu, start, end, use):
    """Mean bits to name the kind of each word in ks[start:end]."""
    x = np.zeros(J, dtype=np.int32)
    out = np.empty(C)
    tot = 0.0
    for t in range(start, end):
        context(ks, t, 0, is_end, C, x)
        predict(x, P1, R, T, Tn, mu, C, out, use)
        tot -= np.log2(out[ks[t]])
    return tot / (end - start)


class Skip:
    def __init__(self, ks, is_end, C, beta=2.0, mu=8.0):
        self.C = C
        self.is_end = is_end
        self.mu = mu
        B = np.zeros((J, C + 1, C), dtype=np.float32)
        self.T = np.zeros((J - 1, C + 1, C + 1, C), dtype=np.float32)
        count(ks, is_end, C, B, self.T, 0, len(ks))
        self.R, self.P1, self.uni = ratios(B, beta)
        self.Tn = self.T.sum(axis=3)

    def bits(self, ks, start, end, use=J):
        return bits(ks, self.is_end, self.C, self.P1, self.R, self.T, self.Tn, self.mu, start, end, use)
