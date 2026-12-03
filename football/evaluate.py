"""Scoring and the walk-forward split from PREREG.md."""
import json
import os

import numpy as np

TRAIN_FROM = 2012
VALID = 2023
TEST = [2024, 2025, 2026]
STACK = [2019, 2020, 2021, 2022]      # earlier seasons predicted the same walk-forward way, used only to fit blends
EPS = 1e-12


def logloss_each(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))


def scores(p, y):
    """Mean log loss, Brier (sum over the three outcomes), ranked probability score, accuracy."""
    p = np.asarray(p, dtype=float)
    onehot = np.eye(3)[y]
    cp, co = np.cumsum(p, 1)[:, :2], np.cumsum(onehot, 1)[:, :2]
    return {"n": int(len(y)), "logloss": float(logloss_each(p, y).mean()),
            "brier": float(((p - onehot) ** 2).sum(1).mean()),
            "rps": float((((cp - co) ** 2).sum(1) / 2).mean()),
            "acc": float((p.argmax(1) == y).mean())}


def boot_diff(pa, pb, y, n=4000, seed=0):
    """Paired bootstrap of mean log loss(a) - log loss(b). Negative means a is better."""
    d = logloss_each(np.asarray(pa), y) - logloss_each(np.asarray(pb), y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    means = d[idx].mean(1)
    return {"diff": float(d.mean()), "lo": float(np.quantile(means, 0.025)), "hi": float(np.quantile(means, 0.975))}


def folds(season):
    """(name, train mask, predict mask) for the validation fold and each test season."""
    out = [("stack%d" % s, (season >= TRAIN_FROM) & (season < s), season == s) for s in STACK]
    out.append(("valid", (season >= TRAIN_FROM) & (season < VALID), season == VALID))
    for s in TEST:
        out.append(("test%d" % s, (season >= TRAIN_FROM) & (season < s), season == s))
    return out


def walk_forward(fit_predict, season, eligible):
    """fit_predict(train_idx, pred_idx, fold_name) -> probabilities (len(pred_idx), 3).
    Returns an array (n, 3) filled on validation and test seasons (NaN elsewhere)."""
    P = np.full((len(season), 3), np.nan)
    for name, tr, te in folds(season):
        tr_idx = np.where(tr & eligible)[0]
        te_idx = np.where(te)[0]
        if len(te_idx) == 0:
            continue
        P[te_idx] = fit_predict(tr_idx, te_idx, name)
    return P


def report(name, P, y, season, scope, market=None, extra=None):
    """Scores on validation and on the pooled test seasons, with the gap to the market."""
    out = {"model": name}
    for label, mask in (("valid", season == VALID), ("test", np.isin(season, TEST))):
        k = mask & scope & np.isfinite(P).all(1) & (y >= 0)
        if market is not None:
            k &= np.isfinite(market).all(1)
        if k.sum() == 0:
            continue
        s = scores(P[k], y[k])
        if market is not None:
            s["market_logloss"] = float(logloss_each(market[k], y[k]).mean())
            s.update({"vs_market_" + a: b for a, b in boot_diff(P[k], market[k], y[k]).items()})
        out[label] = s
    if extra:
        out.update(extra)
    return out


def show(r):
    line = "%-34s" % r["model"]
    for label in ("valid", "test"):
        if label in r:
            s = r[label]
            line += " | %s n=%d ll=%.4f rps=%.4f acc=%.3f" % (label, s["n"], s["logloss"], s["rps"], s["acc"])
            if "vs_market_diff" in s:
                line += " vs mkt %+.4f [%+.4f,%+.4f]" % (s["vs_market_diff"], s["vs_market_lo"], s["vs_market_hi"])
    print(line, flush=True)


def save_result(path, r):
    allr = json.load(open(path)) if os.path.exists(path) else {}
    allr[r["model"]] = r
    json.dump(allr, open(path, "w"), indent=1)
