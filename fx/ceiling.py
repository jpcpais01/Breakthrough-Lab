"""Diagnostic (not a win line): the same trading rule with ZERO latency (enter at the quote of the decision second).
Shows whether any realistic execution speed could rescue the taker edge. Usage: python fx/ceiling.py"""
import numpy as np
from common import load, boot_days, GRID_DIR, _pick


def zero_lat(d, f, h, k):
    spr = d["spr_now"].astype(np.float64)
    sig = np.where(f > k * spr, 1, np.where(f < -k * spr, -1, 0)).astype(np.int8)
    take = _pick(d["t"], sig, h)
    pnl = np.zeros(take.sum()); tt = d["t"][take]; s = sig[take]
    yrs, idx = d["year"][take], d["idx"][take]
    for y in np.unique(yrs):
        g = np.load(f"{GRID_DIR}/grid_{y}.npz"); m = yrs == y
        e, x = idx[m], idx[m] + h                       # decisions never sit next to a closed market
        pnl[m] = np.where(s[m] > 0, g["bid"][x] - g["ask"][e], g["bid"][e] - g["ask"][x]) * 1e4
    return pnl, tt


for part, cross, preds in [("test", False, lambda h: (np.load("/data/preds_baselines_test.npz")[f"lgb{h}"] + np.load("/data/preds_nn_mlp_es_test.npz")[f"nn{h}"]) / 2),
                           ("xtest", True, lambda h: (np.load("/data/preds_cross_test.npz")[f"cross{h}"] + np.load("/data/preds_nn_xmlp_test.npz")[f"nn{h}"]) / 2)]:
    d = load(part, cross=cross)
    for h in [10, 60]:
        f = preds(h)
        for k in [1, 2, 3]:
            pnl, tt = zero_lat(d, f, h, k)
            ci = boot_days(tt, lambda i: pnl[i].mean(), 300) if len(pnl) > 20 else [np.nan] * 2
            print(f"{part} blend h={h} k={k}: zero-latency C1 n={len(pnl)} mean {pnl.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] pips", flush=True)
