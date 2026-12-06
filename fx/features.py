"""Causal features and targets at 10-second decision points, one file per year.

Every feature at decision second t uses grid rows with time <= t only.
Targets and trade prices use rows after t. Writes fx_data/feat_<year>.npz.

Usage: python fx/features.py <grid_dir> <out_dir> <year> [...]
"""
import sys, time
import numpy as np
import polars as pl

PIP = 1e4
LAGS = [1, 2, 3, 5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600]
HORIZONS = [10, 60, 300]
STEP = 10        # seconds between decision points
MAX_AGE = 60     # skip decisions when the last tick is older than this
LATENCY = 1      # seconds between decision and entry


def at(t, q):
    """Row index of the last grid second <= q (grid times t are sorted)."""
    return np.searchsorted(t, q, side="right") - 1


def build(grid_dir, out_dir, year):
    t0 = time.time()
    g = np.load(f"{grid_dir}/grid_{year}.npz")
    t, bid, ask = g["t"], g["bid"], g["ask"]
    bv, av, n, age = g["bv"].astype(np.float64), g["av"].astype(np.float64), g["n"].astype(np.float64), g["age"]
    mid = (bid + ask) / 2 * PIP
    spr = (ask - bid) * PIP
    imb = (bv - av) / np.maximum(bv + av, 1e-9)

    # cumulative sums for windowed statistics
    d1 = np.diff(mid, prepend=mid[0])
    gap = np.diff(t, prepend=t[0]) != 1
    d1[gap] = 0.0                               # no return across a closed period
    c_sq = np.cumsum(d1 ** 2)
    c_n = np.cumsum(n)
    c_spr = np.cumsum(spr)
    c_imb = np.cumsum(imb)
    s = pl.Series(mid)
    hi300, lo300 = s.rolling_max(300, min_samples=1).to_numpy(), s.rolling_min(300, min_samples=1).to_numpy()
    hi3600, lo3600 = s.rolling_max(3600, min_samples=1).to_numpy(), s.rolling_min(3600, min_samples=1).to_numpy()

    # decision points
    cand = np.nonzero((t % STEP == 0) & (age <= MAX_AGE) & (t - 3600 >= t[0]))[0]
    tt = t[cand]
    i = cand
    # future rows must exist exactly (no closed period inside the horizon)
    ok = np.ones(len(i), bool)
    fut = {}
    for h in HORIZONS + [LATENCY] + [LATENCY + h for h in HORIZONS]:
        j = at(t, tt + h)
        ok &= (t[np.clip(j, 0, len(t) - 1)] == tt + h)
        fut[h] = np.clip(j, 0, len(t) - 1)
    i, tt = i[ok], tt[ok]
    fut = {h: v[ok] for h, v in fut.items()}

    F, names = [], []
    def add(name, v):
        names.append(name); F.append(np.asarray(v, np.float32))

    for L in LAGS:
        add(f"ret_{L}", mid[i] - mid[at(t, tt - L)])
    for L in [10, 60, 300, 3600]:
        j = at(t, tt - L)
        add(f"rv_{L}", np.sqrt((c_sq[i] - c_sq[j]) / L) * np.sqrt(60))   # pips per sqrt(minute)
        add(f"ticks_{L}", (c_n[i] - c_n[j]) / L)
    for L in [10, 60]:
        j = at(t, tt - L)
        add(f"imb_{L}", (c_imb[i] - c_imb[j]) / L)
        add(f"spr_{L}", (c_spr[i] - c_spr[j]) / L)
    add("imb", imb[i]); add("spr", spr[i]); add("age", np.minimum(age[i], MAX_AGE))
    add("micro", spr[i] / 2 * imb[i])
    add("ticks_1", n[i])
    add("hi300", mid[i] - hi300[i]); add("lo300", mid[i] - lo300[i])
    add("hi3600", mid[i] - hi3600[i]); add("lo3600", mid[i] - lo3600[i])
    sod = (tt % 86400) / 86400 * 2 * np.pi
    moh = (tt % 3600) / 3600 * 2 * np.pi
    add("tod_s", np.sin(sod)); add("tod_c", np.cos(sod))
    add("moh_s", np.sin(moh)); add("moh_c", np.cos(moh))
    add("dow", ((tt // 86400) + 3) % 7)     # 0 = Monday
    add("round50", (mid[i] + 25) % 50 - 25)  # pips from the nearest 50-pip level
    add("round10", (mid[i] + 5) % 10 - 5)

    out = dict(t=tt, idx=i.astype(np.int64), X=np.stack(F, 1), names=np.array(names),
               spr_now=spr[i].astype(np.float32))
    for h in HORIZONS:
        out[f"y{h}"] = (mid[fut[h]] - mid[i]).astype(np.float32)
        e, x = fut[LATENCY], fut[LATENCY + h]
        # long: buy ask at entry, sell bid at exit; short: sell bid, buy ask (pips)
        out[f"long{h}"] = ((bid[x] - ask[e]) * PIP).astype(np.float32)
        out[f"short{h}"] = ((bid[e] - ask[x]) * PIP).astype(np.float32)
        out[f"mid{h}"] = (mid[x] - mid[e]).astype(np.float32)   # latency-shifted mid move (C0)
    np.savez(f"{out_dir}/feat_{year}.npz", **out)
    print(f"{year}: {len(i):,} decisions, {len(names)} features, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    import os
    os.makedirs(sys.argv[2], exist_ok=True)
    for y in sys.argv[3:]:
        build(sys.argv[1], sys.argv[2], int(y))
