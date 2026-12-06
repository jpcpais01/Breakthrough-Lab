"""Descriptive checks around the session rule (NOT win lines; run after the sealed result): per year, nearby windows."""
import numpy as np
import polars as pl
D = "/data/m1"
def load(side, years):
    df = pl.concat([pl.read_csv(f"{D}/EURUSD_{y}_{side}.csv.gz") for y in years])
    return dict(zip(df["timestamp"].to_numpy() // 1000, df["open"].to_numpy()))
B, A = load("bid", range(2013, 2027)), load("ask", range(2013, 2027))
def rule(start, end, h0, h1, side=-1):
    out = []
    for d in np.arange(np.datetime64(start, "D"), np.datetime64(end, "D")):
        if (d.astype(np.int64) + 3) % 7 >= 5: continue
        t0 = int(d.astype("datetime64[s]").astype(np.int64)) + h0 * 3600; t1 = int(d.astype("datetime64[s]").astype(np.int64)) + h1 * 3600
        if t0 in B and t1 in A and t0 in A and t1 in B:
            out.append(((B[t0] - A[t1]) if side < 0 else (B[t1] - A[t0])) * 1e4)
    return np.array(out)
print("sell 09-12 UTC by calendar year (pips/day, days):")
for y in range(2013, 2027):
    p = rule(f"{y}-01-01", f"{y+1}-01-01", 9, 12)
    print(f"  {y}: {p.mean():+.2f} ({len(p)})" + ("  <- untouched test from 2022-07-11" if y >= 2022 else ""))
print("nearby windows on the untouched period 2022-07-11..2026-11-19 (sell):")
for h0, h1 in [(7, 10), (8, 11), (8, 12), (9, 11), (9, 12), (9, 13), (10, 12), (10, 13), (11, 14)]:
    p = rule("2022-07-11", "2026-11-20", h0, h1)
    print(f"  {h0:02d}-{h1:02d}: {p.mean():+.2f} pips/day, t = {p.mean()/p.std()*np.sqrt(len(p)):+.1f}")
print("buy in US hours on the same period (the other half of the published pattern):")
for h0, h1 in [(13, 16), (14, 17), (15, 18), (16, 19), (17, 20)]:
    p = rule("2022-07-11", "2026-11-20", h0, h1, side=+1)
    print(f"  {h0:02d}-{h1:02d}: {p.mean():+.2f} pips/day, t = {p.mean()/p.std()*np.sqrt(len(p)):+.1f}")
p = rule("2022-07-11", "2026-11-20", 9, 12)
print(f"daily std {p.std():.1f} pips, Sharpe per year at C1 ~ {p.mean()/p.std()*np.sqrt(250):.2f}")
