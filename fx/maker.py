"""Addendum B: passive entry. Rest a limit order on the near side when the forecast is strong; fill only if
the opposite quote trades through our price by THROUGH pips within REST seconds; exit as a taker h s after the fill.

Usage: python fx/maker.py <preds.npz> <key> <h> <part> [--cross]
  e.g. python fx/maker.py /data/preds_cross_val.npz cross60 60 xval --cross
"""
import sys
import numpy as np
import numba
from common import load, boot_days, price_level, FEE_BP, GRID_DIR, DAY

import os
REST, LAT = 10, 1
THROUGH = float(os.environ.get("THROUGH", "0.1"))   # pips; 0 = fill on touch (optimistic bracket)


@numba.njit(cache=True)
def simulate(t_dec, side, gidx, gbid, gask, h, rest, through, lat):
    """side: +1 buy, -1 sell, 0 none. gidx: grid row of each decision. Returns pnl (pips), fill flag, fill row.
    Trades do not overlap: a new order only after the previous one is finished."""
    n = len(t_dec)
    pnl = np.zeros(n); filled = np.zeros(n, np.bool_); busy_until = -1
    for k in range(n):
        s = side[k]
        if s == 0 or t_dec[k] < busy_until:
            continue
        e = gidx[k] + lat
        if e + rest + h >= len(gbid):
            continue
        limit = gbid[e] if s > 0 else gask[e]
        done = t_dec[k] + lat + rest
        for j in range(e + 1, e + rest + 1):
            hit = (gask[j] <= limit - through) if s > 0 else (gbid[j] >= limit + through)
            if hit:
                x = j + h
                pnl[k] = (gbid[x] - limit) if s > 0 else (limit - gask[x])
                filled[k] = True
                done = t_dec[k] + lat + (j - e) + h
                break
        busy_until = done + 1
    return pnl, filled


def run(d, f, h, k, coin=False, seed=0):
    spr = d["spr_now"].astype(np.float64)
    side = np.where(f > k * spr, 1, np.where(f < -k * spr, -1, 0)).astype(np.int8)
    if coin:
        rng = np.random.default_rng(seed)
        side = (side != 0) * rng.choice(np.array([-1, 1], np.int8), len(side))
    pnl = np.zeros(len(f)); filled = np.zeros(len(f), bool)
    for y in np.unique(d["year"]):
        m = np.nonzero(d["year"] == y)[0]
        g = np.load(f"{GRID_DIR}/grid_{y}.npz")
        # grid rows are consecutive seconds while the market is open; decisions never sit next to a gap
        p, fl = simulate(d["t"][m], side[m].astype(np.int64), d["idx"][m], g["bid"] * 1e4, g["ask"] * 1e4,
                         h, REST, THROUGH, LAT)
        pnl[m], filled[m] = p, fl
    return pnl[filled], d["t"][filled], filled


if __name__ == "__main__":
    pf, key, h, part = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    d = load(part, cross="--cross" in sys.argv)
    f = np.load(pf)[key]
    assert len(f) == len(d["t"]), (len(f), len(d["t"]))
    price = price_level(d)
    for k in [1, 1.5, 2, 3]:
        out = []
        for coin in [False, True]:
            pnl, tt, filled = run(d, f, h, k, coin)
            fee = 2 * FEE_BP * price[filled]
            ci = boot_days(tt, lambda i: pnl[i].mean(), n_boot=300) if len(pnl) >= 20 else [np.nan, np.nan]
            out.append(f"{'coin ' if coin else 'model'} fills={len(pnl):6d} mean={pnl.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] "
                       f"HL={np.mean(pnl - fee):+.3f}")
        print(f"{key} k={k}: " + " | ".join(out), flush=True)
