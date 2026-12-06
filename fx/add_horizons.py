"""Extra horizons for addendum C, aligned row for row with feat_<year>.npz (NaN where the hold crosses a closed market).

Usage: python fx/add_horizons.py <grid_dir> <feat_dir> <year> [...]
"""
import sys
import numpy as np

H, LAT, PIP = [900, 1800], 1, 1e4


def build(grid_dir, feat_dir, year):
    g = np.load(f"{grid_dir}/grid_{year}.npz")
    d = np.load(f"{feat_dir}/feat_{year}.npz")
    t, bid, ask = g["t"], g["bid"], g["ask"]
    mid = (bid + ask) / 2 * PIP
    tt, i = d["t"], d["idx"]
    out = {}
    def row(q):
        j = np.clip(np.searchsorted(t, q, side="right") - 1, 0, len(t) - 1)
        return j, t[j] == q
    e, ok_e = row(tt + LAT)
    for h in H:
        x, ok_x = row(tt + LAT + h)
        y, ok_y = row(tt + h)
        ok = ok_e & ok_x & ok_y
        nan = lambda v: np.where(ok, v, np.nan).astype(np.float32)
        out[f"y{h}"] = nan(mid[y] - mid[i])
        out[f"long{h}"] = nan((bid[x] - ask[e]) * PIP)
        out[f"short{h}"] = nan((bid[e] - ask[x]) * PIP)
        out[f"mid{h}"] = nan(mid[x] - mid[e])
    np.savez(f"{feat_dir}/feath_{year}.npz", **out)
    print(year, {k: float(np.mean(np.isfinite(v))) for k, v in out.items() if k.startswith("y")}, flush=True)


if __name__ == "__main__":
    for y in sys.argv[3:]:
        build(sys.argv[1], sys.argv[2], int(y))
