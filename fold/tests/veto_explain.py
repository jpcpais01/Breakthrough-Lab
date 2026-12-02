"""Level by level: what the kinds model has counted for a context and two rival next words.

    python tests/veto_explain.py "look at these big" dogs dog
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, veto as V, chain as CH, kn

from numba import njit


@njit(cache=True)
def levels(keys, cnt, tot, n1, n2, n3, nk, x, off, gran, gmap, lens, C, k1, k2, res):
    """res[lev] = seen, kinds seen after it, share handed down, then for each rival: count, expected, P."""
    out = np.full(C, 1.0 / C)
    new = np.zeros(C)
    L = lens.shape[0]
    for lev in range(L):
        if lens[lev] > 0:
            ckey = CH.view_key(lev, x, off, gran, gmap, lens[lev], 0)
            cslot = kn.find(keys, ckey)
            if keys[cslot] != ckey or tot[cslot] == 0:
                return lev
            t = float(tot[cslot])
            a1, a2, a3 = n1[cslot], n2[cslot], n3[cslot]
        else:
            ckey = np.uint64(lev + 1) * CH.M2
            t = float(nk[0, 0])
            a1, a2, a3 = nk[0, 1], nk[0, 2], nk[0, 3]
        d1, d2, d3 = kn._discounts(nk, lev + 1)
        gamma = d1 * a1 + d2 * a2 + d3 * a3
        seen = 0
        for k in range(C):
            key = CH.with_kind(ckey, k)
            slot = kn.find(keys, key)
            c = cnt[slot] if keys[slot] == key else 0
            seen += c > 0
            disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
            new[k] = (max(c - disc, 0.0) + gamma * out[k]) / t
            if k == k1:
                res[lev, 3] = c
                res[lev, 4] = t * out[k]
            if k == k2:
                res[lev, 6] = c
                res[lev, 7] = t * out[k]
        res[lev, 0] = t
        res[lev, 1] = seen
        res[lev, 2] = gamma / t
        res[lev, 5] = new[k1]
        res[lev, 8] = new[k2]
        for k in range(C):
            out[k] = new[k]
    return L


fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
cnt_w = np.bincount(train, minlength=len(words))
def members(k, n=5):
    ix = np.nonzero(model.kind[:len(cnt_w)] == k)[0]
    return "/".join(words[i] for i in ix[np.argsort(-cnt_w[ix])[:n]])
args = sys.argv[1:]
for a in range(0, len(args), 3):
    ctx, w1, w2 = args[a].split(), args[a + 1], args[a + 2]
    ids = model.ids(["."] + ctx + [w1])
    ks = model.kind[ids].astype(np.int32)
    x = model.stack(ks)[len(ids) - 1]
    k1, k2 = int(model.kind[model.wid[w1]]), int(model.kind[model.wid[w2]])
    print("context: %s | %s = kind %d [%s] | %s = kind %d [%s]" % (" ".join(ctx), w1, k1, members(k1), w2, k2, members(k2)))
    keys, cnt, tot, n1, n2, n3, nk = model.KT()
    off, gran, lens, nlev, gmap = model.VW()
    res = np.zeros((int(nlev[0]), 9))
    n = levels(keys, cnt, tot, n1, n2, n3, nk[0], x, off[0], gran[0], gmap, lens[0, :nlev[0]], model.C, k1, k2, res)
    for lev in range(n):
        r = res[lev]
        print("  last %d kinds: seen %7.0f, %3d kinds after it, handed down %.3f | %s: count %5.0f, expected %7.2f, P %.5f | %s: count %5.0f, expected %7.2f, P %.5f" % (
            lev, r[0], r[1], r[2], w1, r[3], r[4], r[5], w2, r[6], r[7], r[8]))
    if n < len(res):
        print("  last %d kinds: not seen" % n)
