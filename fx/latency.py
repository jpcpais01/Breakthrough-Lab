"""Addendum D: P&L of the same rule against execution latency, from raw EUR/USD ticks (millisecond time stamps).

Entry: the quote in force at t + L (t = decision second). Exit: the quote in force h seconds after entry. Costs: cross bid/ask + COMM pips per side.
k is picked on validation for each latency, then applied to test.
Usage: python fx/latency.py <raw_root>
"""
import sys, glob
import numpy as np
import polars as pl
from common import load, boot_days, _pick

RAW = sys.argv[1]
COMM = 0.035
LATS = [0.0, 0.1, 0.25, 0.5, 1.0]
KS = [1, 1.5, 2, 3]


def ticks(year):
    files = sorted(glob.glob(f"{RAW}/fxds{year}/EURUSD/{year}/*/*_ticks.csv"))
    df = pl.concat([pl.read_csv(f, has_header=False, new_columns=["ts", "bid", "ask", "bv", "av"],
                                schema_overrides={"ts": pl.Utf8}) for f in files if __import__("os").path.getsize(f) > 0])
    df = df.with_columns(pl.col("ts").str.strptime(pl.Datetime("ms"), "%Y.%m.%d %H:%M:%S%.3f").alias("dt")).sort("dt")
    ms = df["dt"].cast(pl.Int64).to_numpy()
    b, a = df["bid"].to_numpy(), df["ask"].to_numpy()
    lo, hi = np.minimum(b, a), np.maximum(b, a)
    ok = (lo > 0) & ((hi - lo) / lo < 0.005)
    return ms[ok], lo[ok] * 1e4, hi[ok] * 1e4


def pnl_at(d, f, h, k, lat, tk):
    spr = d["spr_now"].astype(np.float64)
    sig = np.where(f > k * spr, 1, np.where(f < -k * spr, -1, 0)).astype(np.int8)
    take = _pick(d["t"], sig, h + 2)
    s, tt, yr = sig[take], d["t"][take], d["year"][take]
    out = np.full(len(s), np.nan)
    for y in np.unique(yr):
        ms, bid, ask = tk[y]
        m = yr == y
        t_ms = tt[m].astype(np.int64) * 1000              # grid row t holds the last tick before t (ms)
        when = t_ms + int(lat * 1000)
        side = "left" if lat == 0.0 else "right"
        e = np.clip(np.searchsorted(ms, when, side=side) - 1, 0, len(ms) - 1)   # quote in force at entry
        x = np.clip(np.searchsorted(ms, when + h * 1000, side="right") - 1, 0, len(ms) - 1)   # in force at exit
        ok = ms[e] > t_ms - 60000
        p = np.where(s[m] > 0, bid[x] - ask[e], bid[e] - ask[x]) - 2 * COMM
        out[np.nonzero(m)[0][ok]] = p[ok]
    keep = np.isfinite(out)
    return out[keep], tt[keep]


def run(vpart, tpart, cross, pv, pt, label, years_v, years_t):
    tk = {y: ticks(y) for y in sorted(set(years_v) | set(years_t))}
    dv, dt = load(vpart, cross=cross), load(tpart, cross=cross)
    for h in [10, 60]:
        for lat in LATS:
            k = max(KS, key=lambda k: (lambda p: p[0].mean() if len(p[0]) >= 50 else -9)(pnl_at(dv, pv(h), h, k, lat, tk)))
            p, tt = pnl_at(dt, pt(h), h, k, lat, tk)
            ci = boot_days(tt, lambda i: p[i].mean(), 300) if len(p) >= 20 else [np.nan] * 2
            print(f"{label} h={h:2d} latency {lat*1000:4.0f} ms: k={k} test n={len(p):5d} mean {p.mean():+.3f} "
                  f"[{ci[0]:+.3f}, {ci[1]:+.3f}] pips", flush=True)
    del tk


if __name__ == "__main__":
    B = lambda s, key: np.load(f"/data/preds_{s}.npz")[key]
    run("xval", "xtest", True,
        lambda h: (B("cross_val", f"cross{h}") + B("nn_xmlp_val", f"nn{h}")) / 2,
        lambda h: (B("cross_test", f"cross{h}") + B("nn_xmlp_test", f"nn{h}")) / 2, "A (2018)", [2017], [2018])
    run("val", "test", False,
        lambda h: (B("baselines_val", f"lgb{h}") + B("nn_mlp_es_val", f"nn{h}")) / 2,
        lambda h: (B("baselines_test", f"lgb{h}") + B("nn_mlp_es_test", f"nn{h}")) / 2, "main (2022)", [2020, 2021], [2022])
