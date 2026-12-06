"""Track M: features and targets from 1-minute bid/ask candles (Dukascopy, tradesensedev/dukascopy-data releases).

Every quantity at decision minute m uses bars that closed at or before m. Writes /data/m1/feat_m1.npz.
Usage: python fx/m1_features.py <m1_dir>
"""
import sys, time
import numpy as np
import polars as pl

D = sys.argv[1] if len(sys.argv) > 1 else "/data/m1"
YEARS = range(2013, 2027)
OTHERS = ["GBPUSD", "USDJPY", "USDCHF", "EURGBP", "EURJPY", "XAUUSD"]
H = [1, 5, 15]                       # minutes
LAGS = [1, 2, 3, 5, 10, 15, 30, 60, 120, 240]
PIP = 1e4
T0 = int(np.datetime64("2013-01-01T00:00", "s").astype(np.int64))
T1 = int(np.datetime64("2026-12-01T00:00", "s").astype(np.int64))
N = (T1 - T0) // 60


def side(pair, s):
    fr = []
    for y in YEARS:
        try:
            fr.append(pl.read_csv(f"{D}/{pair}_{y}_{s}.csv.gz"))
        except Exception as e:
            print("missing", pair, y, s, e)
    df = pl.concat(fr)
    i = ((df["timestamp"].to_numpy() // 1000 - T0) // 60).astype(np.int64)
    ok = (i >= 0) & (i < N)
    out = {}
    for c in ["open", "high", "low", "close", "volume"]:
        a = np.full(N, np.nan)
        a[i[ok]] = df[c].to_numpy()[ok]
        out[c] = a
    return out


def ffill(a):
    idx = np.where(np.isfinite(a), np.arange(len(a)), 0)
    np.maximum.accumulate(idx, out=idx)
    return a[idx]


t0 = time.time()
eb, ea = side("EURUSD", "bid"), side("EURUSD", "ask")
live = np.isfinite(eb["close"]) & np.isfinite(ea["close"]) & (np.nan_to_num(eb["volume"]) > 0)
bc, ac = ffill(eb["close"]), ffill(ea["close"])
bo, ao = eb["open"], ea["open"]                          # NaN where no bar: no trade can start there
mid = (bc + ac) / 2 * PIP
hi = ffill((eb["high"] + ea["high"]) / 2) * PIP
lo = ffill((eb["low"] + ea["low"]) / 2) * PIP
spr = (ac - bc) * PIP
vol = np.nan_to_num(eb["volume"])
print(f"EUR/USD loaded {time.time()-t0:.0f}s, live minutes {live.sum():,}", flush=True)

r1 = np.nan_to_num(np.diff(mid, prepend=mid[0]))      # leading minutes before the first quote are NaN
c_sq, c_vol = np.cumsum(r1 ** 2), np.cumsum(vol)
s = pl.Series(mid)
rmax = {w: s.rolling_max(w, min_samples=1).to_numpy() for w in [60, 240]}
rmin = {w: s.rolling_min(w, min_samples=1).to_numpy() for w in [60, 240]}

m = np.arange(240, N - max(H) - 2)
ok = live[m] & np.isfinite(bo[m + 1]) & np.isfinite(ao[m + 1])
for h in H:
    ok &= np.isfinite(bo[m + 1 + h]) & np.isfinite(ao[m + 1 + h])
m = m[ok]
F, names = [], []
def add(n, v):
    names.append(n); F.append(np.asarray(v, np.float32))
for L in LAGS:
    add(f"ret_{L}m", mid[m] - mid[m - L])
for w in [15, 60, 240]:
    add(f"rv_{w}m", np.sqrt((c_sq[m] - c_sq[m - w]) / w))
    add(f"vol_{w}m", (c_vol[m] - c_vol[m - w]) / w)
add("vol_1m", vol[m]); add("range_1m", hi[m] - lo[m])
add("range_5m", np.max([hi[m - j] for j in range(5)], 0) - np.min([lo[m - j] for j in range(5)], 0))
add("spr", spr[m])
for w in [60, 240]:
    add(f"hi_{w}m", mid[m] - rmax[w][m]); add(f"lo_{w}m", mid[m] - rmin[w][m])
tt = T0 + (m + 1) * 60                                    # decision time = close of bar m
sod, moh = (tt % 86400) / 86400 * 2 * np.pi, (tt % 3600) / 3600 * 2 * np.pi
add("tod_s", np.sin(sod)); add("tod_c", np.cos(sod)); add("moh_s", np.sin(moh)); add("moh_c", np.cos(moh))
add("dow", ((tt // 86400) + 3) % 7)
add("round50", (mid[m] + 25) % 50 - 25); add("round10", (mid[m] + 5) % 10 - 5)

lm = {"EURUSD": np.log((bc + ac) / 2) * PIP}
for p in OTHERS:
    b, a = side(p, "bid"), side(p, "ask")
    lm[p] = np.log((ffill(b["close"]) + ffill(a["close"])) / 2) * PIP
    for L in [1, 2, 5, 15, 60]:
        add(f"{p}_ret_{L}m", lm[p][m] - lm[p][m - L])
    print(f"{p} done {time.time()-t0:.0f}s", flush=True)
for name, syn in [("tri_gbp", lm["EURGBP"] + lm["GBPUSD"]), ("tri_jpy", lm["EURJPY"] - lm["USDJPY"])]:
    gap = lm["EURUSD"] - syn
    add(f"{name}_lvl", gap[m] - np.round(np.nanmedian(gap[:500000])))   # removes only a constant from 2013 data
    add(f"{name}_d1", gap[m] - gap[m - 1]); add(f"{name}_d5", gap[m] - gap[m - 5])

out = dict(t=tt.astype(np.int64), X=np.stack(F, 1), names=np.array(names), spr_now=spr[m].astype(np.float32),
           price=((bc[m] + ac[m]) / 2).astype(np.float32))
for h in H:
    hs = h * 60
    out[f"y{hs}"] = (mid[m + h] - mid[m]).astype(np.float32)
    out[f"long{hs}"] = ((bo[m + 1 + h] - ao[m + 1]) * PIP).astype(np.float32)
    out[f"short{hs}"] = ((bo[m + 1] - ao[m + 1 + h]) * PIP).astype(np.float32)
    out[f"mid{hs}"] = (((bo[m + 1 + h] + ao[m + 1 + h]) - (bo[m + 1] + ao[m + 1])) / 2 * PIP).astype(np.float32)
np.savez(f"{D}/feat_m1.npz", **out)
print(f"{len(m):,} decisions, {len(names)} features, {time.time()-t0:.0f}s")
