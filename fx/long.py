"""Addendum C: 15- and 30-minute holds with LightGBM on the same features.

Usage: python fx/long.py [--test]   (validation: fit 2013-2019, score 2020-2021; --test: fit 2013-2021, score 2022)
"""
import os, sys, json, time
import numpy as np
import lightgbm as lgb
from common import load, skill, trade, trade_summary, price_level, FEAT_DIR

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TEST = "--test" in sys.argv
fit_part, eval_part, tag = ("trainval", "test", "test") if TEST else ("train", "val", "val")
H = [900, 1800]


def with_h(part, every):
    d = load(part, every=every)
    from common import SPLITS, DAY
    y0, y1 = SPLITS[part]
    extra = {}
    for y in range(y0, y1 + 1):
        e = np.load(f"{FEAT_DIR}/feath_{y}.npz")
        f = np.load(f"{FEAT_DIR}/feat_{y}.npz")["t"][::every]
        for k in e.files:
            extra.setdefault(k, []).append(e[k][::every])
        extra.setdefault("t", []).append(f)
    extra = {k: np.concatenate(v) for k, v in extra.items()}
    keep = np.isin(extra["t"], d["t"])                 # same purge as load()
    for k in extra:
        if k != "t":
            d[k] = extra[k][keep]
    return d


def sub(d, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in d.items()}


t0 = time.time()
tr, ev = with_h(fit_part, 2), with_h(eval_part, 1)
iters = json.load(open(f"{RES}/long_iters.json")) if TEST else {}
params = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=5000,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, num_threads=4, verbose=-1)
results, preds = {}, {}
for h in H:
    mt = np.isfinite(tr[f"y{h}"])
    me = np.isfinite(ev[f"y{h}"]) & np.isfinite(ev[f"long{h}"])
    a, b = sub(tr, mt), sub(ev, me)
    y = a[f"y{h}"]
    yc = np.clip(y, -8 * y.std(), 8 * y.std())
    dtr = lgb.Dataset(a["X"][::2], yc[::2])
    if TEST:
        m = lgb.train(params, dtr, num_boost_round=iters[str(h)])
        f = m.predict(b["X"])
    else:
        dva = lgb.Dataset(b["X"][::8], b[f"y{h}"][::8], reference=dtr)
        m = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        iters[str(h)] = m.best_iteration
        f = m.predict(b["X"], num_iteration=m.best_iteration)
    preds[f"lgb{h}"] = f
    price = price_level(b)
    sk = skill(b, f, h)
    row = {"skill": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in sk.items()}, "trade": {}}
    print(f"h={h} iters {iters[str(h)]} R2={sk['r2']*100:+.3f}% CI={np.round(np.array(sk['r2_ci'])*100,3)} corr={sk['corr']:+.4f}", flush=True)
    for cost in ["C0", "C1", "C2"]:
        line = []
        for k in [1, 1.5, 2, 3]:
            pnl, tt = trade(b, f, h, k, cost, price)
            s = trade_summary(pnl, tt, boot=(cost != "C0"))
            row["trade"][f"{cost}_k{k}"] = {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in s.items()}
            line.append(f"k{k}: n={s['n']} {s['mean']:+.3f}" + (f" [{s['ci'][0]:+.2f},{s['ci'][1]:+.2f}]" if 'ci' in s else ""))
        print(f"  {cost} " + "  ".join(line), flush=True)
    results[f"lgb{h}"] = row
os.makedirs(RES, exist_ok=True)
if not TEST:
    json.dump(iters, open(f"{RES}/long_iters.json", "w"))
json.dump(results, open(f"{RES}/long_{tag}.json", "w"), indent=1)
np.savez(f"/data/preds_long_{tag}.npz", **preds)
print(f"done {time.time()-t0:.0f}s")
