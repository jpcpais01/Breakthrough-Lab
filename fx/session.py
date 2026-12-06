"""Track S: sell EUR/USD at 09:00 UTC (bid), buy back at 12:00 UTC (ask), every weekday. One fixed rule.

Usage: python fx/session.py [m1_dir]
"""
import sys
import numpy as np
import polars as pl

D = sys.argv[1] if len(sys.argv) > 1 else "/data/m1"
FEE_BP = 0.45


def bars(side, years):
    df = pl.concat([pl.read_csv(f"{D}/EURUSD_{y}_{side}.csv.gz") for y in years])
    return dict(zip(df["timestamp"].to_numpy() // 1000, df["open"].to_numpy()))


def run(label, start, end):
    y0, y1 = int(start[:4]), int(end[:4])
    b, a = bars("bid", range(y0, y1 + 1)), bars("ask", range(y0, y1 + 1))
    d0 = np.datetime64(start, "D"); d1 = np.datetime64(end, "D")
    pnl, fee, days = [], [], []
    for d in np.arange(d0, d1):
        if (d.astype(np.int64) + 3) % 7 >= 5:          # weekend
            continue
        t9 = int(d.astype("datetime64[s]").astype(np.int64)) + 9 * 3600
        t12 = t9 + 3 * 3600
        if t9 in b and t12 in a:                       # both bars exist (no holiday gap)
            p = (b[t9] - a[t12]) * 1e4
            pnl.append(p); fee.append(2 * FEE_BP * b[t9]); days.append(t9 // 86400)
    pnl, fee, days = np.array(pnl), np.array(fee), np.array(days)
    wk = (days + 3) // 7
    u, inv = np.unique(wk, return_inverse=True)
    rng = np.random.default_rng(0)
    def ci(x):
        sums = np.bincount(inv, x, len(u)); cnt = np.bincount(inv, minlength=len(u))
        bs = [sums[i].sum() / cnt[i].sum() for i in (rng.integers(0, len(u), len(u)) for _ in range(2000))]
        return np.percentile(bs, [2.5, 97.5])
    c1, c2 = ci(pnl), ci(pnl - fee)
    print(f"{label:28s} days {len(pnl):5d}  C1 {pnl.mean():+.3f} pips/day [{c1[0]:+.3f}, {c1[1]:+.3f}]  "
          f"C2 {np.mean(pnl - fee):+.3f} [{c2[0]:+.3f}, {c2[1]:+.3f}]  total C1 {pnl.sum():+.0f} pips  "
          f"hit rate {np.mean(pnl > 0):.3f}", flush=True)
    return pnl


run("train 2013-2019 (seen)", "2013-01-01", "2020-01-01")
run("validation 2020-2021 (seen)", "2020-01-01", "2022-01-01")
p = run("SEALED 2022-07-11..2026-11-19", "2022-07-11", "2026-11-20")
