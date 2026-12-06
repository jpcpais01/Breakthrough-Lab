"""Track A: does adding other pairs help? LightGBM with EUR/USD-only features vs with cross-pair features.

Validation: fit 2013-2016, score 2017.  --test: fit 2013-2017 with the validation iteration counts, score 2018
(only the part of 2018 the other pairs cover). Same targets, costs and trading rule as the main track.
"""
import os, sys, json, time
import numpy as np
import lightgbm as lgb
from common import skill, trade, trade_summary, price_level, HORIZONS, DAY

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TEST = "--test" in sys.argv
FEAT = "/data/feat"
fit_years, eval_years = ([2013, 2014, 2015, 2016, 2017], [2018]) if TEST else ([2013, 2014, 2015, 2016], [2017])
tag = "test" if TEST else "val"


def load(years, every):
    out = {}
    for y in years:
        d, x = np.load(f"{FEAT}/feat_{y}.npz"), np.load(f"{FEAT}/featx_{y}.npz")
        for k in d.files:
            if k != "names":
                out.setdefault(k, []).append(d[k][::every])
        out.setdefault("XX", []).append(x["X"][::every])
        out.setdefault("year", []).append(np.full(len(d["t"][::every]), y, np.int16))
        names = list(d["names"]) + list(x["names"])
    out = {k: np.concatenate(v) for k, v in out.items()}
    keep = out["t"] <= out["t"].max() - DAY                      # purge gap
    keep &= ~np.isnan(out["XX"][:, 0])                            # only seconds where USD/JPY is live
    out = {k: v[keep] for k, v in out.items()}
    out["names"] = names
    return out


t0 = time.time()
tr, ev = load(fit_years, 2), load(eval_years, 1)
price = price_level(ev)
print(f"fit {len(tr['t']):,} eval {len(ev['t']):,} ({time.time()-t0:.0f}s)", flush=True)
iters = json.load(open(f"{RES}/cross_iters.json")) if TEST else {}
params = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=5000,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, num_threads=4, verbose=-1)
results, preds = {}, {}
for h in HORIZONS:
    y = tr[f"y{h}"]
    yc = np.clip(y, -8 * y.std(), 8 * y.std())
    for name, cols in [("eur_only", slice(0, tr["X"].shape[1])), ("cross", slice(None))]:
        Xtr = np.concatenate([tr["X"], tr["XX"]], 1)[:, cols]
        Xev = np.concatenate([ev["X"], ev["XX"]], 1)[:, cols]
        dtr = lgb.Dataset(Xtr, yc, free_raw_data=True)
        key = f"{name}{h}"
        if TEST:
            m = lgb.train(params, dtr, num_boost_round=iters[key])
            f = m.predict(Xev)
        else:
            dva = lgb.Dataset(Xev[::4], ev[f"y{h}"][::4], reference=dtr)
            m = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
            iters[key] = m.best_iteration
            f = m.predict(Xev, num_iteration=m.best_iteration)
        preds[key] = f
        del Xtr, Xev, dtr
        names = tr["names"][cols]
        imp = sorted(zip(m.feature_importance("gain"), names), reverse=True)[:8]
        sk = skill(ev, f, h, base=preds[f"eur_only{h}"] if name == "cross" else None)
        row = {"skill": {a: (b.tolist() if hasattr(b, "tolist") else b) for a, b in sk.items()}, "trade": {}}
        line = []
        for cost in ["C0", "C1", "C2"]:
            for k in [1, 1.5, 2, 3]:
                pnl, tt = trade(ev, f, h, k, cost, price)
                s = trade_summary(pnl, tt, boot=(cost == "C1"))
                row["trade"][f"{cost}_k{k}"] = {a: (b.tolist() if hasattr(b, "tolist") else b) for a, b in s.items()}
                if cost == "C1":
                    line.append(f"k{k}: n={s['n']} {s['mean']:+.3f}" + (f" [{s['ci'][0]:+.2f},{s['ci'][1]:+.2f}]" if 'ci' in s else ""))
        results[key] = row
        print(f"{name:8s} h={h:3d} R2={sk['r2']*100:+.3f}% CI={np.round(np.array(sk['r2_ci'])*100,3)} corr={sk['corr']:+.4f}"
              + (f" gain {sk['dr2_vs_base']*100:+.3f}% CI {np.round(np.array(sk['dr2_ci'])*100,3)}" if 'dr2_vs_base' in sk else ""), flush=True)
        print("    top: " + ", ".join(n for _, n in imp), flush=True)
        print("    C1 " + "  ".join(line), flush=True)
os.makedirs(RES, exist_ok=True)
if not TEST:
    json.dump(iters, open(f"{RES}/cross_iters.json", "w"))
json.dump(results, open(f"{RES}/cross_{tag}.json", "w"), indent=1)
np.savez(f"/data/preds_cross_{tag}.npz", **preds)
print(f"done {time.time()-t0:.0f}s")
