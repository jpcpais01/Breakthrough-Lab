"""Features from other pairs at the same EUR/USD decision seconds (track A of the preregistration).

For each other pair: log moves over recent lags (basis points), book imbalance, spread, staleness.
Plus the two triangles: EUR/USD against EUR/GBP x GBP/USD and against EUR/JPY / USD/JPY (gap in bp,
its level and its recent change). Rows line up with fx_data/feat_<year>.npz. NaN where a pair has no data.

Usage: python fx/cross_features.py <grid_dir> <feat_dir> <year> [...]
"""
import sys, os, time
import numpy as np

PAIRS = ["USDJPY", "GBPUSD", "USDCHF", "EURGBP", "EURJPY", "XAUUSD"]
LAGS = [1, 2, 5, 10, 30, 60, 300]


def logmid_at(g, tt):
    """log mid (in bp units) of the last quote at or before each second; NaN when stale (>60 s) or missing."""
    t = g["t"]
    j = np.searchsorted(t, tt, side="right") - 1
    ok = (j >= 0) & (j < len(t))
    jj = np.clip(j, 0, len(t) - 1)
    ok &= (t[jj] > tt - 60) & (g["age"][jj] <= 60)   # same second-grid convention as EUR/USD
    lm = np.log((g["bid"][jj] + g["ask"][jj]) / 2) * 1e4
    return np.where(ok, lm, np.nan), jj, ok


def build(grid_dir, feat_dir, year):
    t0 = time.time()
    d = np.load(f"{feat_dir}/feat_{year}.npz")
    tt = d["t"]
    ge = np.load(f"{grid_dir}/grid_{year}.npz")
    eu = {L: logmid_at(ge, tt - L)[0] for L in [0, 10, 60]}
    F, names = [], []
    def add(n, v):
        names.append(n); F.append(np.asarray(v, np.float32))
    lm0 = {}
    for p in PAIRS:
        f = f"{grid_dir}/grid_{p}_{year}.npz"
        if not os.path.exists(f):
            for L in LAGS: add(f"{p}_ret_{L}", np.full(len(tt), np.nan))
            for n in ["imb", "spr", "age"]: add(f"{p}_{n}", np.full(len(tt), np.nan))
            lm0[p] = {L: np.full(len(tt), np.nan) for L in [0, 10, 60]}
            continue
        g = np.load(f)
        now, jj, ok = logmid_at(g, tt)
        lm0[p] = {0: now}
        for L in LAGS:
            past = logmid_at(g, tt - L)[0]
            add(f"{p}_ret_{L}", now - past)
            if L in (10, 60):
                lm0[p][L] = past
        bv, av = g["bv"][jj].astype(np.float64), g["av"][jj].astype(np.float64)
        add(f"{p}_imb", np.where(ok, (bv - av) / np.maximum(bv + av, 1e-9), np.nan))
        add(f"{p}_spr", np.where(ok, (g["ask"][jj] - g["bid"][jj]) / g["bid"][jj] * 1e4, np.nan))
        add(f"{p}_age", np.where(ok, g["age"][jj], np.nan))
    # triangles: EUR/USD vs EUR/GBP * GBP/USD, and vs EUR/JPY / USD/JPY (bp)
    for name, syn in [("tri_gbp", lambda L: lm0["EURGBP"][L] + lm0["GBPUSD"][L]),
                      ("tri_jpy", lambda L: lm0["EURJPY"][L] - lm0["USDJPY"][L])]:
        gap0 = eu[0] - syn(0)
        add(f"{name}_lvl", gap0)            # no-arbitrage value is exactly 0 (the mirror stores JPY prices / 100)
        add(f"{name}_d10", gap0 - (eu[10] - syn(10)))
        add(f"{name}_d60", gap0 - (eu[60] - syn(60)))
    np.savez(f"{feat_dir}/featx_{year}.npz", X=np.stack(F, 1), names=np.array(names))
    cover = np.mean(~np.isnan(F[0]))
    print(f"{year}: {len(names)} cross features, USDJPY coverage {cover:.2f}, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    for y in sys.argv[3:]:
        build(sys.argv[1], sys.argv[2], int(y))
