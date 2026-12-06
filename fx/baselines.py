"""B1 ridge and B2 LightGBM on the hand-made features: fit on train, score on validation.

Usage: python fx/baselines.py [--test]   (--test: refit on 2013-2021, score the sealed 2022 data once)
"""
import sys, json, time
import numpy as np
import lightgbm as lgb
import os
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
from common import load, skill, trade, trade_summary, price_level, HORIZONS

TEST = "--test" in sys.argv
fit_part, eval_part = ("trainval", "test") if TEST else ("train", "val")
tag = "test" if TEST else "val"
KS = [1, 1.5, 2, 3]


def ridge_fit(X, y, lam=1.0, chunk=1_000_000):
    """Ridge on standardised features, accumulated in chunks to keep memory flat."""
    mu = X.mean(0, dtype=np.float64)
    sd = X.std(0, dtype=np.float64) + 1e-9
    p = X.shape[1]
    A, b = np.zeros((p, p)), np.zeros(p)
    ym = y.mean()
    for s in range(0, len(X), chunk):
        Z = (X[s:s + chunk].astype(np.float64) - mu) / sd
        A += Z.T @ Z
        b += Z.T @ (y[s:s + chunk] - ym)
    w = np.linalg.solve(A / len(X) + lam * 1e-3 * np.eye(p), b / len(X))
    return lambda X2: ((X2.astype(np.float64) - mu) / sd) @ w + ym


t0 = time.time()
tr = load(fit_part)
ev = load(eval_part)
price = price_level(ev)
X, Xe = tr["X"], ev["X"]
print(f"fit {len(X):,} rows, eval {len(Xe):,} rows, {time.time()-t0:.0f}s", flush=True)
best_iter = json.load(open(RES + "/lgb_iters.json")) if TEST else {}
results = {}
preds = {}
for h in HORIZONS:
    y = tr[f"y{h}"].astype(np.float64)
    clip = 8 * y.std()
    yc = np.clip(y, -clip, clip)
    preds[f"ridge{h}"] = ridge_fit(X, yc)(Xe)
    # LightGBM on a quarter of the rows (decisions 40 s apart), early stopping on the validation part only
    sub = slice(None, None, 4)
    params = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=5000,
                  feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0,
                  num_threads=4, verbose=-1)
    dtr = lgb.Dataset(X[sub], yc[sub], free_raw_data=True)
    if TEST:
        m = lgb.train(params, dtr, num_boost_round=best_iter[str(h)])
    else:
        dva = lgb.Dataset(Xe[::8], ev[f"y{h}"][::8], reference=dtr)
        m = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        best_iter[str(h)] = m.best_iteration
    preds[f"lgb{h}"] = m.predict(Xe, num_iteration=None if TEST else m.best_iteration)
    imp = sorted(zip(m.feature_importance("gain"), tr["names"]), reverse=True)[:10]
    print(f"h={h}: lgb iters {m.best_iteration if not TEST else best_iter[str(h)]}, top features "
          + ", ".join(f"{n}" for _, n in imp), flush=True)
    for name in ["ridge", "lgb"]:
        f = preds[f"{name}{h}"]
        sk = skill(ev, f, h, base=preds[f"ridge{h}"] if name == "lgb" else None)
        row = {"skill": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in sk.items()}, "trade": {}}
        for cost in ["C0", "C1", "C2"]:
            for k in KS:
                pnl, tt = trade(ev, f, h, k, cost, price)
                s = trade_summary(pnl, tt, boot=(cost != "C0"))
                row["trade"][f"{cost}_k{k}"] = {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in s.items()}
        results[f"{name}{h}"] = row
        print(f"  {name:5s} h={h:3d} R2={sk['r2']*100:+.3f}% corr={sk['corr']:+.4f} CI={np.round(np.array(sk['r2_ci'])*100,3)}"
              + (f" dR2 vs ridge {sk['dr2_vs_base']*100:+.3f}% CI {np.round(np.array(sk['dr2_ci'])*100,3)}" if 'dr2_vs_base' in sk else ""), flush=True)
        for cost in ["C0", "C1", "C2"]:
            print("    " + cost + "  " + "  ".join(
                f"k{k}: n={row['trade'][f'{cost}_k{k}']['n']} mean={row['trade'][f'{cost}_k{k}']['mean']:+.3f}"
                for k in KS), flush=True)

import os
os.makedirs(RES, exist_ok=True)
if not TEST:
    json.dump(best_iter, open(RES + "/lgb_iters.json", "w"))
json.dump(results, open(RES + f"/baselines_{tag}.json", "w"), indent=1)
np.savez(f"/data/preds_baselines_{tag}.npz", **preds)
print(f"done {time.time()-t0:.0f}s")
