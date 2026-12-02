"""How far are a kind's own words from the kind's company? (Same distance as company.py.)
This gives the yardstick for "a pair keeps the company of a kind"."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import stack_look as SL
train, words, wid, kind, C, nm, is_end = SL.setup()
ks = kind[train].astype(np.int64)
V = len(words)
cnt = np.bincount(train, minlength=V)
alpha = 5.0
left = np.bincount(ks[1:] * C + ks[:-1], minlength=C * C).reshape(C, C).astype(float)    # left[Z, x]
right = np.bincount(ks[:-1] * C + ks[1:], minlength=C * C).reshape(C, C).astype(float)
ul = left.sum(0) / left.sum() + 1e-12
ur = right.sum(0) / right.sum() + 1e-12
for lo, hi in ((100, 300), (300, 1000), (1000, 10 ** 9)):
    ws = np.nonzero((cnt >= lo) & (cnt < hi))[0]
    idx = np.full(V, -1); idx[ws] = np.arange(len(ws))
    w1 = idx[train[1:]]; ok = w1 >= 0
    WL = np.bincount(w1[ok] * C + ks[:-1][ok], minlength=len(ws) * C).reshape(len(ws), C).astype(float)
    w0 = idx[train[:-1]]; ok = w0 >= 0
    WR = np.bincount(w0[ok] * C + ks[1:][ok], minlength=len(ws) * C).reshape(len(ws), C).astype(float)
    d = np.empty(len(ws))
    for i, w in enumerate(ws):
        z = kind[w]
        l = left[z] - WL[i]; r = right[z] - WR[i]              # the kind without this word
        if l.sum() < 25 or r.sum() < 25:
            d[i] = np.nan; continue
        ql = np.log((l + alpha * ul) / (l.sum() + alpha)); qr = np.log((r + alpha * ur) / (r.sum() + alpha))
        pl = WL[i] / WL[i].sum(); pr = WR[i] / WR[i].sum()
        d[i] = ((pl * (np.log(np.maximum(pl, 1e-300)) - ql)).sum() + (pr * (np.log(np.maximum(pr, 1e-300)) - qr)).sum()) / np.log(2)
    d = d[~np.isnan(d)]
    print("words seen %d to %d times: %d words, distance to their own kind (without them): 10/25/50/75/90%% = %s" % (
        lo, hi, len(d), np.percentile(d, [10, 25, 50, 75, 90]).round(2)))
