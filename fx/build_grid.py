"""Turn Dukascopy EUR/USD ticks (FX-Data/FX-Data-EURUSD-DS CSVs) into a 1-second grid.

One file per year: fx_data/grid_<year>.npz with, for every second where the market is open:
  t       int64   epoch second (UTC) at the END of the second; the row describes the book as of t
  bid,ask float64 last quote seen at or before t (forward filled)
  bv,av   float32 top-of-book sizes of that last quote (millions)
  n       int16   number of ticks inside (t-1, t]
  age     float32 seconds since the last tick (staleness)
Seconds more than 10 minutes after the last tick (weekends, holidays) are dropped.

Usage: python fx/build_grid.py <raw_root> <out_dir> [<PAIR>] <year> [<year> ...]   (pair defaults to EURUSD)
"""
import sys, os, glob, time
import numpy as np
import polars as pl


def read_year(raw_root, year, pair="EURUSD"):
    files = sorted(glob.glob(f"{raw_root}/fxds{year}/EURUSD/{year}/*/*_ticks.csv")) if pair == "EURUSD" else \
        sorted(glob.glob(f"{raw_root}/{pair}{year}/{pair}/{year}/*/*_ticks.csv"))
    if not files:
        raise SystemExit(f"no files for {year}")
    frames = []
    for i in range(0, len(files), 400):
        chunk = files[i:i + 400]
        df = pl.concat([
            pl.read_csv(f, has_header=False, new_columns=["ts", "bid", "ask", "bv", "av"],
                        schema_overrides={"ts": pl.Utf8, "bid": pl.Float64, "ask": pl.Float64,
                                          "bv": pl.Float32, "av": pl.Float32})
            for f in chunk if os.path.getsize(f) > 0])
        frames.append(df)
    df = pl.concat(frames)
    df = df.with_columns(pl.col("ts").str.strptime(pl.Datetime("ms"), "%Y.%m.%d %H:%M:%S%.3f").alias("dt"))
    df = df.sort("dt")
    return df


def build(raw_root, out_dir, year, pair="EURUSD"):
    t0 = time.time()
    df = read_year(raw_root, year, pair)
    ms = df["dt"].cast(pl.Int64).to_numpy()            # epoch milliseconds
    bid, ask = df["bid"].to_numpy(), df["ask"].to_numpy()
    lo, hi = np.minimum(bid, ask), np.maximum(bid, ask)  # guard against column order
    bv, av = df["bv"].to_numpy(), df["av"].to_numpy()
    good = (lo > 0) & np.isfinite(lo) & np.isfinite(hi) & ((hi - lo) / lo < 0.005)
    ms, lo, hi, bv, av = ms[good], lo[good], hi[good], bv[good], av[good]
    # second bucket: a tick at 10:00:00.333 belongs to the second ending at 10:00:01
    sec = ms // 1000 + 1
    t_all = np.arange(sec[0], sec[-1] + 1, dtype=np.int64)
    # index of last tick with sec <= t
    last = np.searchsorted(sec, t_all, side="right") - 1
    n = np.bincount(sec - sec[0], minlength=len(t_all)).astype(np.int32)
    age = (t_all * 1000 - ms[last]) / 1000.0
    keep = age <= 600
    t_all, last, n, age = t_all[keep], last[keep], n[keep], age[keep]
    os.makedirs(out_dir, exist_ok=True)
    name = f"grid_{year}" if pair == "EURUSD" else f"grid_{pair}_{year}"
    np.savez(f"{out_dir}/{name}.npz", t=t_all, bid=lo[last], ask=hi[last],
             bv=bv[last].astype(np.float32), av=av[last].astype(np.float32),
             n=np.minimum(n, 32000).astype(np.int16), age=age.astype(np.float32))
    print(f"{pair} {year}: {len(ms):,} ticks -> {len(t_all):,} open seconds, "
          f"median spread {np.median(hi - lo) * 1e4:.3f} pips, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    raw, out = sys.argv[1], sys.argv[2]
    pair = "EURUSD"
    for a in sys.argv[3:]:
        if a.isdigit():
            build(raw, out, int(a), pair)
        else:
            pair = a
