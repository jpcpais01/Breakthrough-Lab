"""Addendum G: the dollar clock. Sell USD 01:00->04:00 UTC, buy USD 09:00->12:00 UTC, on four USD pairs.

P&L per leg in basis points of price, at the bar-open bid/ask (C1); C2 adds 0.45 bp per side.
Usage: python fx/dollar_clock.py [start end]   (default: the untouched 2022-07-11 .. 2026-11-19)
"""
import sys, warnings
import numpy as np
warnings.filterwarnings("ignore", "Mean of empty slice")
import polars as pl

D = "/data/m1"
START, END = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("2022-07-11", "2026-11-20")
FEE = 0.45
# +1: the pair rises when the dollar weakens (EUR/USD, GBP/USD); -1: USD is the base (USD/CHF, USD/JPY)
PAIRS = {"EURUSD": +1, "GBPUSD": +1, "USDCHF": -1, "USDJPY": -1}
WINDOWS = {"asia": (1, 4, "sell_usd"), "europe": (9, 12, "buy_usd")}
NEW = [(p, w) for p in PAIRS for w in WINDOWS if not (p == "EURUSD" and w == "europe")]


def load(p, side):
    y0, y1 = int(START[:4]), int(END[:4])
    df = pl.concat([pl.read_csv(f"{D}/{p}_{y}_{side}.csv.gz") for y in range(y0, y1 + 1)])
    return dict(zip(df["timestamp"].to_numpy() // 1000, df["open"].to_numpy()))


days = [int(d.astype("datetime64[s]").astype(np.int64)) for d in np.arange(np.datetime64(START, "D"), np.datetime64(END, "D"))
        if (d.astype(np.int64) + 3) % 7 < 5]
legs = {}
for p, sgn in PAIRS.items():
    B, A = load(p, "bid"), load(p, "ask")
    for w, (h0, h1, what) in WINDOWS.items():
        long_pair = (what == "sell_usd") == (sgn > 0)     # selling USD = buying EUR/USD, selling USD/JPY
        v = np.full(len(days), np.nan)
        for i, t in enumerate(days):
            t0, t1 = t + h0 * 3600, t + h1 * 3600
            if t0 in B and t1 in A and t0 in A and t1 in B:
                mid0 = (B[t0] + A[t0]) / 2
                v[i] = ((B[t1] - A[t0]) if long_pair else (B[t0] - A[t1])) / mid0 * 1e4
        legs[(p, w)] = v

wk = (np.array(days) // 86400 + 3) // 7
u, inv = np.unique(wk, return_inverse=True)
rng = np.random.default_rng(0)
def ci(x):
    ok = np.isfinite(x); xs, iv = x[ok], inv[ok]
    s, c = np.bincount(iv, xs, len(u)), np.bincount(iv, minlength=len(u))
    bs = []
    for _ in range(2000):
        k = rng.integers(0, len(u), len(u)); bs.append(s[k].sum() / c[k].sum())
    return np.percentile(bs, [2.5, 97.5])

print(f"period {START} .. {END}, {len(days)} weekdays; bp per trade at C1 [95% week bootstrap] | C2")
for (p, w), v in legs.items():
    c = ci(v); tag = "" if (p, w) in NEW else "   (already tested, not in the basket)"
    print(f"  {p} {w:6s}: {np.nanmean(v):+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]  C2 {np.nanmean(v) - 2 * FEE:+.3f}  n={np.isfinite(v).sum()}{tag}")
with np.errstate(all="ignore"):
    basket = np.nanmean(np.stack([legs[k] for k in NEW]), 0)
c = ci(basket)
print(f"BASKET of {len(NEW)} new legs: {np.nanmean(basket):+.3f} bp/leg/day [{c[0]:+.3f}, {c[1]:+.3f}]  "
      f"C2 {np.nanmean(basket) - 2 * FEE:+.3f}  WG={'PASS' if c[0] > 0 else 'fail'}")
with np.errstate(all="ignore"):
    allb = np.nanmean(np.stack(list(legs.values())), 0)
s = allb[np.isfinite(allb)]
print(f"all 8 legs: {s.mean():+.3f} bp/leg/day, daily Sharpe x sqrt(250) = {s.mean() / s.std() * np.sqrt(250):.2f}")
