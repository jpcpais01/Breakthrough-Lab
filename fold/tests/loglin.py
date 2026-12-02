"""Do the witnesses combine better by multiplying than by averaging?
Held-out bits for the next kind: linear mix against the normalised product."""
import sys, os, time, numpy as np
from numba import njit
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, kn

M1, M2, S33 = kn.M1, kn.M2, kn.S33
ZERO, ONE = np.uint64(0), np.uint64(1)


@njit(cache=True)
def prob_all(keys, cnt, tot, n1, n2, n3, nk, buf, m, C, out):
    """out[k] = Kneser-Ney P(k | buf[0:m]) for every kind k."""
    for k in range(C):
        out[k] = 1.0 / C
    t0 = nk[0, 0]
    if t0 > 0:
        d1, d2, d3 = kn._discounts(nk, 1)
        gamma = d1 * nk[0, 1] + d2 * nk[0, 2] + d3 * nk[0, 3]
        base = np.uint64(1) * M2
        for k in range(C):
            key = (base ^ (np.uint64(k) + M1)) * M2
            key ^= key >> S33
            if key == ZERO:
                key = ONE
            slot = kn.find(keys, key)
            c = cnt[slot] if keys[slot] == key else 0
            disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
            out[k] = (max(c - disc, 0.0) + gamma * out[k]) / t0
    for n in range(2, m + 2):
        ckey = kn.gram_key(buf, m - 1, n - 1)
        cslot = kn.find(keys, ckey)
        if keys[cslot] != ckey or tot[cslot] == 0:
            break
        h0 = np.uint64(n) * M2
        for j in range(m - n + 1, m):
            h0 = (h0 ^ (np.uint64(buf[j]) + M1)) * M2
            h0 ^= h0 >> S33
        d1, d2, d3 = kn._discounts(nk, n)
        gamma = d1 * n1[cslot] + d2 * n2[cslot] + d3 * n3[cslot]
        t = tot[cslot]
        for k in range(C):
            h = (h0 ^ (np.uint64(k) + M1)) * M2
            h ^= h >> S33
            if h == ZERO:
                h = ONE
            slot = kn.find(keys, h)
            c = cnt[slot] if keys[slot] == h else 0
            disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
            out[k] = (max(c - disc, 0.0) + gamma * out[k]) / t


@njit(cache=True)
def all_logs(keys, cnt, tot, n1, n2, n3, nk, ks, X, off, gran, gmap, C, start, end, LP):
    """LP[i - start, e, k] = log P_e(k | view e of the stack before word i)."""
    E = off.shape[0]
    buf = np.zeros(F.ORDER, dtype=np.int32)
    out = np.zeros(C)
    for i in range(start, end):
        for e in range(E):
            F.fill(X[i], off, gran, gmap, e, buf)
            prob_all(keys[e], cnt[e], tot[e], n1[e], n2[e], n3[e], nk[e], buf, F.NSLOT, C, out)
            for k in range(C):
                LP[i - start, e, k] = np.log(out[k])


if __name__ == "__main__":
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts)
    model = F.Fold(train, words, C=400, rules=None, witnesses=F.WITNESSES, bits_k=25)
    hk = model.kind[held].astype(np.int32)
    X = model.stack(hk)
    N = 40000
    half = len(hk) // 2
    t0 = time.time()
    LP = np.zeros((2 * N, len(model.lam), model.C), dtype=np.float32)
    all_logs(*model.KT(), hk, X, model.off, model.gran, model.gmap, model.C, half - N, half + N, LP)
    tgt = hk[half - N:half + N]
    print("all kinds for %d places: %.0f s" % (2 * N, time.time() - t0), flush=True)
    P = np.exp(LP)
    print("check: sums", P[:5].sum(2))

    def lin(lam, a, b):
        return float(-np.log2((P[a:b] * lam[None, :, None]).sum(1)[np.arange(b - a), tgt[a:b]]).mean())

    def prod(lam, a, b):
        s = (LP[a:b] * lam[None, :, None]).sum(1)
        s -= s.max(1, keepdims=True)
        lz = np.log(np.exp(s).sum(1))
        return float(-((s[np.arange(b - a), tgt[a:b]] - lz) / np.log(2)).mean())

    E = P.shape[1]
    for e in range(E):
        one = np.zeros(E); one[e] = 1
        print("witness %d alone: %.4f" % (e, lin(one, N, 2 * N)))
    eq = np.full(E, 1.0 / E)
    print("linear equal %.4f | product equal (geometric mean) %.4f | product, all powers 0.5: %.4f | powers 1: %.4f" % (
        lin(eq, N, 2 * N), prod(eq, N, 2 * N), prod(np.full(E, 0.5), N, 2 * N), prod(np.ones(E), N, 2 * N)))
    # tune the powers on the first part by coordinate search
    lam = eq.copy()
    best = prod(lam, 0, N)
    for it in range(6):
        for e in range(E):
            for step in (0.1, -0.1, 0.05, -0.05):
                tr = lam.copy(); tr[e] = max(0.0, tr[e] + step)
                v = prod(tr, 0, N)
                if v < best - 1e-5:
                    best, lam = v, tr
    print("product tuned on the first part: powers %s -> %.4f on the second part (first %.4f)" % (np.round(lam, 2), prod(lam, N, 2 * N), best))
    ll, _ = F.tune_shares(P[:N][np.arange(N), :, tgt[:N]])
    print("linear tuned: shares %s -> %.4f" % (np.round(ll, 2), lin(ll, N, 2 * N)))
    np.save(os.path.join(D.DATA, "loglin_powers.npy"), lam)
