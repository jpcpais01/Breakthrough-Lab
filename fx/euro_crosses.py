"""Addendum H: sell EUR crosses 09:00 -> 12:00 UTC. Is the session move euro weakness or dollar strength?"""
import os, numpy as np, polars as pl
D = "/data/m1"
PAIRS = ["EURGBP", "EURJPY", "EURCHF", "EURAUD", "EURCAD"]
def load(p, side):
    fs = [f"{D}/{p}_{y}_{side}.csv.gz" for y in range(2003, 2027) if os.path.exists(f"{D}/{p}_{y}_{side}.csv.gz")]
    df = pl.concat([pl.read_csv(f) for f in fs])
    return dict(zip(df["timestamp"].to_numpy() // 1000, df["open"].to_numpy()))
days = np.array([int(d.astype("datetime64[s]").astype(np.int64)) for d in np.arange(np.datetime64("2003-01-01", "D"), np.datetime64("2026-11-20", "D"))
                 if (d.astype(np.int64) + 3) % 7 < 5])
legs = {}
for p in PAIRS:
    B, A = load(p, "bid"), load(p, "ask")
    v = np.full(len(days), np.nan)
    for i, t in enumerate(days):
        t0, t1 = t + 9 * 3600, t + 12 * 3600
        if t0 in B and t1 in A and t0 in A:
            v[i] = (B[t0] - A[t1]) / ((B[t0] + A[t0]) / 2) * 1e4
    legs[p] = v
wk = (days // 86400 + 3) // 7
rng = np.random.default_rng(0)
def ci(x, m):
    ok = np.isfinite(x) & m; u, iv = np.unique(wk[ok], return_inverse=True)
    s, c = np.bincount(iv, x[ok]), np.bincount(iv)
    bs = [(lambda k: s[k].sum() / c[k].sum())(rng.integers(0, len(u), len(u))) for _ in range(2000)]
    return np.nanmean(x[ok]), np.percentile(bs, [2.5, 97.5]), ok.sum()
ts = lambda s: int(np.datetime64(s, "s").astype(np.int64))
periods = {"2003-2012": (days < ts("2013-01-01")), "2013-2021": (days >= ts("2013-01-01")) & (days < ts("2022-01-01")),
           "2022-07..2026-11": days >= ts("2022-07-11"), "all": np.ones(len(days), bool)}
import warnings; warnings.filterwarnings("ignore")
for p, v in legs.items():
    print(f"{p}: " + "  ".join(f"{k} {(lambda r: f'{r[0]:+.2f} [{r[1][0]:+.2f},{r[1][1]:+.2f}] n={r[2]}')(ci(v, m))}" for k, m in periods.items()))
basket = np.nanmean(np.stack(list(legs.values())), 0)
for k, m in periods.items():
    r = ci(basket, m); print(f"BASKET {k}: {r[0]:+.3f} bp/day [{r[1][0]:+.3f}, {r[1][1]:+.3f}] days={r[2]}" + (f"  WH={'PASS' if r[1][0] > 0 else 'fail'}" if k == "all" else ""))
