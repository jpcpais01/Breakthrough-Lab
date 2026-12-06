"""Descriptive (after the sealed result): is the session rule fragile to the exact minute, and what are its drawdowns?"""
import numpy as np, polars as pl
from zoneinfo import ZoneInfo
import datetime as dt
D = "/data/m1"
def load(side, y0, y1):
    df = pl.concat([pl.read_csv(f"{D}/EURUSD_{y}_{side}.csv.gz") for y in range(y0, y1 + 1)])
    return dict(zip(df["timestamp"].to_numpy() // 1000, df["open"].to_numpy()))
B, A = load("bid", 2022, 2026), load("ask", 2022, 2026)
days = [d for d in np.arange(np.datetime64("2022-07-11", "D"), np.datetime64("2026-11-20", "D")) if (d.astype(np.int64) + 3) % 7 < 5]
T = [int(d.astype("datetime64[s]").astype(np.int64)) for d in days]
def run(e_off, x_off):
    out = []
    for t in T:
        t0, t1 = t + 9 * 3600 + e_off * 60, t + 12 * 3600 + x_off * 60
        if t0 in B and t1 in A: out.append((B[t0] - A[t1]) * 1e4)
    return np.array(out)
print("entry/exit minute shifts (pips/day on 2022-07-11..2026-11-19):")
for e in [-10, -5, -2, 0, 2, 5, 10]:
    print("  entry %+3d min: " % e + "  ".join(f"exit {x:+3d}: {run(e, x).mean():+.2f}" for x in [-10, -5, 0, 5, 10]))
L = ZoneInfo("Europe/London")
out = []
for d in days:
    y, m, dd = (int(s) for s in str(d).split("-"))
    t0 = int(dt.datetime(y, m, dd, 9, 0, tzinfo=L).timestamp()); t1 = int(dt.datetime(y, m, dd, 12, 0, tzinfo=L).timestamp())
    if t0 in B and t1 in A: out.append((B[t0] - A[t1]) * 1e4)
print(f"London-time variant 09-12 local (DST-aware): {np.mean(out):+.2f} pips/day")
p = run(0, 0); eq = np.cumsum(p); dd = eq - np.maximum.accumulate(eq)
print(f"base rule: {p.mean():+.2f} pips/day, total {eq[-1]:+.0f}, max drawdown {dd.min():.0f} pips, "
      f"worst day {p.min():.0f}, best day {p.max():.0f}, win rate {np.mean(p > 0):.3f}")
mon = {}
for t, x in zip([t for t in T if t + 9*3600 in B and t + 12*3600 in A], p):
    k = str(np.datetime64(t, "s"))[:7]; mon[k] = mon.get(k, 0) + x
v = np.array(list(mon.values()))
print(f"months: {len(v)}, positive {np.mean(v > 0):.2f}, worst month {v.min():+.0f} pips, best {v.max():+.0f}")
