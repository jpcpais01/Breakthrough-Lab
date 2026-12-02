"""The opponents that need no neural network.

Kneser-Ney: interpolated modified Kneser-Ney over bytes (Chen and Goodman
discounts), order chosen on the validation windows for each amount read.
PPMd: the 7-Zip/RAR compressor (variant I), order chosen the same way.

Both follow the protocol of the race: read S[:N], then predict bytes 1..L-1 of
each held-out window given the bytes before them in that window.
"""
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

NMAX = 10
PPM_ORDERS = [3, 4, 6, 8, 12, 16]
V = 256


class KN:
    def __init__(self, s: bytes, nmax=NMAX):
        nmax = max(1, min(nmax, len(s)))
        self.nmax = nmax
        raw = [None] + [Counter(s[i:i + k] for i in range(len(s) - k + 1)) for k in range(1, nmax + 1)]
        # continuation counts: in how many different left contexts was this k-gram seen
        cont = [None] + [Counter(g[1:] for g in raw[k + 1]) for k in range(1, nmax)]
        self.top = [None] + [self._table(raw[k]) for k in range(1, nmax + 1)]
        self.low = [None] + [self._table(cont[k]) for k in range(1, nmax)]

    @staticmethod
    def _table(counts):
        cc = Counter(counts.values())
        n1, n2, n3, n4 = cc[1], cc[2], cc[3], cc[4]
        d = None
        if min(n1, n2, n3, n4) > 0:
            y = n1 / (n1 + 2 * n2)
            d = (0.0, 1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3)
        if d is None or not all(0 < d[i] <= i for i in (1, 2, 3)):
            d = (0.0, 0.5, 1.0, 1.5)   # the usual fallback when the estimate is out of range (as in KenLM)
        agg = {}
        for g, c in counts.items():
            a = agg.get(g[:-1])
            if a is None:
                a = agg[g[:-1]] = [0, 0, 0, 0]
            a[0] += c
            a[min(c, 3)] += 1
        return counts, agg, d

    @staticmethod
    def _p(table, ctx, g, p_low):
        counts, agg, d = table
        a = agg.get(ctx)
        if a is None:
            return p_low
        c = counts.get(g, 0)
        back = d[1] * a[1] + d[2] * a[2] + d[3] * a[3]
        return (max(c - d[min(c, 3)], 0.0) + back * p_low) / a[0]

    def bits(self, w: bytes):
        """Total bits for bytes 1..L-1 of window w, for every maximum order 1..nmax."""
        tot = [0.0] * (self.nmax + 1)
        for i in range(1, len(w)):
            p_low = 1.0 / V
            last = p_low
            for k in range(1, self.nmax + 1):
                if k - 1 <= i:
                    ctx = w[i - k + 1:i]
                    g = w[i - k + 1:i + 1]
                    last = self._p(self.top[k], ctx, g, p_low)
                    if k < self.nmax:
                        p_low = self._p(self.low[k], ctx, g, p_low)
                tot[k] -= math.log2(last)
        return tot


def kn_curve(S, Vw, Tw, sizes):
    out = {}
    for N in sizes:
        m = KN(S[:N])
        npos_v = sum(len(w) - 1 for w in Vw)
        npos_t = sum(len(w) - 1 for w in Tw)
        bv = np.sum([m.bits(w) for w in Vw], 0) / npos_v
        bt = np.sum([m.bits(w) for w in Tw], 0) / npos_t
        k = int(np.argmin(bv[1:]) + 1)
        out[str(N)] = {"order": k, "val": float(bv[k]), "test": float(bt[k]),
                       "test_by_order": [float(x) for x in bt[1:]]}
        print(f"kneser-ney N={N}: order {k}, val {bv[k]:.3f}, test {bt[k]:.3f}", flush=True)
        del m
    return out


def _ppm_len(data, order):
    import pyppmd
    return len(pyppmd.compress(data, max_order=order, mem_size=1 << 30))


def _ppm_job(args):
    prefix, windows, order = args
    bits = 0
    for w in windows:
        bits += 8 * (_ppm_len(prefix + w, order) - _ppm_len(prefix + w[:1], order))
    return bits


def ppm_curve(S, Vw, Tw, sizes, workers):
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        for N in sizes:
            pre = S[:N]
            npos_v = sum(len(w) - 1 for w in Vw)
            npos_t = sum(len(w) - 1 for w in Tw)
            bv = list(ex.map(_ppm_job, [(pre, Vw, o) for o in PPM_ORDERS]))
            o = PPM_ORDERS[int(np.argmin(bv))]
            chunks = [Tw[i::workers] for i in range(workers)]
            bt = sum(ex.map(_ppm_job, [(pre, c, o) for c in chunks if c]))
            out[str(N)] = {"order": o, "val": min(bv) / npos_v, "test": bt / npos_t}
            print(f"ppmd N={N}: order {o}, val {min(bv) / npos_v:.3f}, test {bt / npos_t:.3f}", flush=True)
    return out


def ppm_prequential(streams, edges):
    """Read-once curve: mean bits per byte inside each bin (edges[i-1], edges[i]]."""
    best = None
    for o in (6, 12):
        rows = []
        for s in streams:
            sizes = [8 * _ppm_len(s[:e], o) for e in edges]
            rows.append([(sizes[i] - (sizes[i - 1] if i else 0)) / (edges[i] - (edges[i - 1] if i else 0))
                         for i in range(len(edges))])
        r = np.mean(rows, 0)
        if best is None or r[-1] < best[-1]:
            best = r
    return [float(x) for x in best]


def windows(x, seg):
    b = x.tobytes()
    return [b[i:i + seg] for i in range(0, len(b) - seg + 1, seg)]


def selftest():
    rng = np.random.default_rng(0)
    s = bytes(rng.choice([97, 98, 99, 100], 3000, p=[.5, .25, .15, .1]).tolist())
    m = KN(s, 4)
    for ctx in (b"", b"a", b"ab", b"abc", b"zzz", b"az"):
        for n in range(1, 5):
            tot = 0.0
            for c in range(256):
                p_low, last = 1.0 / V, 1.0 / V
                for k in range(1, n + 1):
                    if k - 1 <= len(ctx):
                        cx = ctx[len(ctx) - k + 1:] if k > 1 else b""
                        g = cx + bytes([c])
                        last = m._p(m.top[k], cx, g, p_low)
                        if k < m.nmax:
                            p_low = m._p(m.low[k], cx, g, p_low)
                tot += last
            assert abs(tot - 1) < 1e-9, (ctx, n, tot)
    print("kneser-ney: probabilities sum to 1 for every context and order tested")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
        sys.exit()
    d, out, seg = sys.argv[1], sys.argv[2], int(sys.argv[3])
    sizes = [int(x) for x in sys.argv[4].split(",")]
    S = np.load(f"{d}/fi_S.npy").tobytes()
    Vw = windows(np.load(f"{d}/fi_V.npy"), seg)
    Tw = windows(np.load(f"{d}/fi_T.npy"), seg)
    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    res = {"ppmd": ppm_curve(S, Vw, Tw, sizes, workers), "kn": kn_curve(S, Vw, Tw, sizes)}
    json.dump(res, open(out + ".tmp", "w"), indent=1)
    os.replace(out + ".tmp", out)
    print("baselines done", flush=True)
