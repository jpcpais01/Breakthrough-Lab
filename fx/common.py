"""Shared loading, scoring and trade simulation for the EUR/USD experiments."""
import numpy as np
import numba

HORIZONS = [10, 60, 300]
FEE_BP = 0.45            # trade.xyz growth-mode taker fee per side, basis points (cost level C2)
SPLITS = {"train": (2013, 2019), "val": (2020, 2021), "test": (2022, 2022), "trainval": (2013, 2021),
          # track A (other pairs exist only to mid-2018)
          "xtrain": (2013, 2016), "xval": (2017, 2017), "xtrainval": (2013, 2017), "xtest": (2018, 2018)}
FEAT_DIR = "/data/feat"
GRID_DIR = "/data/grid"
DAY = 86400


def load(part, every=1, feat_dir=FEAT_DIR, cross=False):
    """Concatenate yearly feature files of a split. Drops the last day of the split (purge gap).
    cross=True appends the other-pair features and keeps only seconds where USD/JPY is live."""
    y0, y1 = SPLITS[part]
    keys = None
    out = {}
    for y in range(y0, y1 + 1):
        d = np.load(f"{feat_dir}/feat_{y}.npz")
        if keys is None:
            keys = [k for k in d.files if k != "names"]
            names = list(d["names"])
        for k in keys:
            out.setdefault(k, []).append(d[k][::every])
        out.setdefault("year", []).append(np.full(len(d["t"][::every]), y, np.int16))
        if cross:
            x = np.load(f"{feat_dir}/featx_{y}.npz")
            out["X"][-1] = np.concatenate([out["X"][-1], x["X"][::every]], 1)
            xnames = list(x["names"])
    out = {k: np.concatenate(v) for k, v in out.items()}
    end = out["t"].max() - DAY
    keep = out["t"] <= end
    if cross:
        names = names + xnames
        keep &= ~np.isnan(out["X"][:, len(names) - len(xnames)])
    out = {k: v[keep] for k, v in out.items()}
    out["names"] = names
    return out


def price_level(d):
    """EUR/USD price at each decision (for converting a bp fee into pips)."""
    p = np.empty(len(d["t"]), np.float64)
    for y in np.unique(d["year"]):
        g = np.load(f"{GRID_DIR}/grid_{y}.npz")
        m = d["year"] == y
        p[m] = (g["bid"][d["idx"][m]] + g["ask"][d["idx"][m]]) / 2
    return p


def r2(y, f):
    return 1.0 - np.sum((y - f) ** 2) / np.sum(y ** 2)


def boot_days(t, stat_fn, n_boot=500, seed=0):
    """95% interval of a statistic by resampling whole days. stat_fn(index array) -> float."""
    day = (t // DAY).astype(np.int64)
    days, inv = np.unique(day, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(days)))
    ends = np.append(starts[1:], len(order))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(days), len(days))
        idx = np.concatenate([order[starts[k]:ends[k]] for k in pick])
        vals.append(stat_fn(idx))
    return np.percentile(vals, [2.5, 97.5])


def skill(d, f, h, boot=True, base=None):
    """R² against the zero forecast, correlation, and optional day-bootstrap intervals."""
    y = d[f"y{h}"].astype(np.float64)
    f = f.astype(np.float64)
    res = {"r2": r2(y, f), "corr": float(np.corrcoef(y, f)[0, 1])}
    if boot:
        res["r2_ci"] = boot_days(d["t"], lambda i: r2(y[i], f[i]), n_boot=200)
        if base is not None:
            b = base.astype(np.float64)
            res["dr2_vs_base"] = r2(y, f) - r2(y, b)
            res["dr2_ci"] = boot_days(d["t"], lambda i: r2(y[i], f[i]) - r2(y[i], b[i]), n_boot=200)
    return res


@numba.njit(cache=True)
def _pick(t, sig, h):
    """Greedy non-overlapping trades: take a signal only after the previous trade has closed."""
    out = np.zeros(len(t), np.bool_)
    free = -1
    for k in range(len(t)):
        if sig[k] != 0 and t[k] >= free:
            out[k] = True
            free = t[k] + h + 1
    return out


def trade(d, f, h, k, cost="C1", price=None):
    """Simulate the preregistered threshold rule. Returns per-trade net pips and their times."""
    spr = d["spr_now"].astype(np.float64)
    fee = 0.0
    if cost == "C2":
        fee = 2 * FEE_BP * price          # bp of price, in pips: 1 bp = price pips
    thr = k * (spr + fee)
    sig = np.where(f > thr, 1, np.where(f < -thr, -1, 0)).astype(np.int8)
    take = _pick(d["t"], sig, h)
    s = sig[take]
    if cost == "C0":
        pnl = s * d[f"mid{h}"][take].astype(np.float64)
    else:
        pnl = np.where(s > 0, d[f"long{h}"][take], d[f"short{h}"][take]).astype(np.float64)
        if cost == "C2":
            pnl = pnl - 2 * FEE_BP * price[take]
    return pnl, d["t"][take]


def trade_summary(pnl, tt, boot=True):
    res = {"n": int(len(pnl)), "mean": float(pnl.mean()) if len(pnl) else 0.0,
           "total": float(pnl.sum())}
    if boot and len(pnl) >= 20:
        res["ci"] = boot_days(tt, lambda i: pnl[i].mean(), n_boot=300)
    return res
