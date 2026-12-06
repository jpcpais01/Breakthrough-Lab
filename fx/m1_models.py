"""Track M: ridge, LightGBM, NN and their blend on minute bars.

Validation: fit 2013-2019, score 2020-2021, record choices (model per horizon, k, iterations, NN steps).
--test: refit on 2013-2021 with those choices, score the untouched 2022-07-11 .. 2026-11-19 once.
Usage: python fx/m1_models.py [--test]
"""
import os, sys, json, time
import numpy as np
import lightgbm as lgb
import torch
import torch.nn as nn
from common import skill, trade, trade_summary

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TEST = "--test" in sys.argv
HS = [60, 300, 900]
KS = [1, 1.5, 2, 3]
DAY = 86400
ts = lambda s: int(np.datetime64(s, "s").astype(np.int64))
SPL = {"train": (ts("2013-01-01"), ts("2020-01-01")), "val": (ts("2020-01-01"), ts("2022-01-01")),
       "trainval": (ts("2013-01-01"), ts("2022-01-01")), "test": (ts("2022-07-11"), ts("2026-11-20"))}
torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)

Z = np.load("/data/m1/feat_m1.npz")
ALL = {k: Z[k] for k in Z.files}
NAMES = list(ALL.pop("names"))


def part(p):
    a, b = SPL[p]
    m = (ALL["t"] >= a) & (ALL["t"] < b - DAY)          # one-day purge at the end
    d = {k: v[m] for k, v in ALL.items()}
    d["year"] = (d["t"] // DAY / 365.2425 + 1970).astype(np.int16)
    d["X"] = np.nan_to_num(d["X"])                       # a few early rows lack another pair
    return d


def ridge(Xtr, y, Xev, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Zt = (Xtr - mu) / sd
    w = np.linalg.solve(Zt.T @ Zt / len(Zt) + lam * 1e-3 * np.eye(Zt.shape[1]), Zt.T @ (y - y.mean()) / len(Zt))
    return ((Xev - mu) / sd) @ w + y.mean()


class MLP(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(p, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.GELU(),
                               nn.Dropout(0.1), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, len(HS)))

    def forward(self, x):
        return self.f(x)


def nn_fit(Xtr, Ytr, Xev, Yev=None, steps=None):
    """Targets are divided by each horizon's training std; early stopping on validation R² unless steps is given."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    xs = lambda X: torch.from_numpy(np.clip((X - mu) / sd, -8, 8).astype(np.float32))
    ys = Ytr.std(0)
    Xt, Yt = xs(Xtr), torch.from_numpy(np.clip(Ytr / ys, -6, 6).astype(np.float32))
    Xe = xs(Xev)
    net = MLP(Xt.shape[1])
    total = steps or 3 * (len(Xt) // 1024)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=total, pct_start=0.05)
    pred = lambda X: (net.eval(), torch.cat([net(X[i:i + 65536]) for i in range(0, len(X), 65536)]).detach().numpy() * ys,
                      net.train())[1]
    best, best_state, best_step, step = -1e9, None, total, 0
    hold = np.random.default_rng(1).choice(len(Xe), min(300_000, len(Xe)), replace=False)
    while step < total:
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm) - 1023, 1024):
            b = perm[i:i + 1024]
            loss = ((net(Xt[b]) - Yt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); step += 1
            if Yev is not None and step % 1000 == 0:
                with torch.no_grad():
                    p = pred(Xe[hold])
                sc = sum(1 - ((Yev[hold, k] - p[:, k]) ** 2).sum() / (Yev[hold, k] ** 2).sum() for k in range(len(HS)))
                if sc > best:
                    best, best_step, best_state = sc, step, {k: v.clone() for k, v in net.state_dict().items()}
                print(f"    nn step {step}/{total} hold R2 sum {sc*100:+.3f}%" + (" *" if step == best_step else ""), flush=True)
            if step >= total:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    with torch.no_grad():
        return pred(Xe), best_step


t0 = time.time()
tr, ev = (part("trainval"), part("test")) if TEST else (part("train"), part("val"))
print(f"fit {len(tr['t']):,} eval {len(ev['t']):,}", flush=True)
choice = json.load(open(f"{RES}/m1_choices.json")) if TEST else {"lgb_iters": {}, "nn_steps": None}
preds = {}
Ytr = np.stack([tr[f"y{h}"] for h in HS], 1).astype(np.float64)
Yclip = np.clip(Ytr, -8 * Ytr.std(0), 8 * Ytr.std(0))
params = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=5000, feature_fraction=0.8,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, num_threads=4, verbose=-1)
for k, h in enumerate(HS):
    preds[f"ridge{h}"] = ridge(tr["X"].astype(np.float64), Yclip[:, k], ev["X"].astype(np.float64))
    dtr = lgb.Dataset(tr["X"], Yclip[:, k])
    if TEST:
        m = lgb.train(params, dtr, num_boost_round=choice["lgb_iters"][str(h)])
        preds[f"lgb{h}"] = m.predict(ev["X"])
    else:
        dva = lgb.Dataset(ev["X"][::2], ev[f"y{h}"][::2], reference=dtr)
        m = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        choice["lgb_iters"][str(h)] = m.best_iteration
        preds[f"lgb{h}"] = m.predict(ev["X"], num_iteration=m.best_iteration)
    imp = sorted(zip(m.feature_importance("gain"), NAMES), reverse=True)[:8]
    print(f"h={h}s lgb top: " + ", ".join(n for _, n in imp), flush=True)
Yev = np.stack([ev[f"y{h}"] for h in HS], 1).astype(np.float64)
P, st = nn_fit(tr["X"], Ytr, ev["X"], None if TEST else Yev, choice["nn_steps"] if TEST else None)
if not TEST:
    choice["nn_steps"] = int(st)
for k, h in enumerate(HS):
    preds[f"nn{h}"] = P[:, k]
    preds[f"blend{h}"] = (preds[f"lgb{h}"] + P[:, k]) / 2

results = {}
for h in HS:
    for name in ["ridge", "lgb", "nn", "blend"]:
        f = preds[f"{name}{h}"]
        sk = skill(ev, f, h, base=preds[f"ridge{h}"] if name != "ridge" else None)
        r = {"r2": sk["r2"], "r2_ci": list(sk["r2_ci"]), "corr": sk["corr"]}
        if "dr2_vs_base" in sk:
            r["gain"], r["gain_ci"] = sk["dr2_vs_base"], list(sk["dr2_ci"])
        r["trade"] = {}
        for cost in ["C0", "C1", "C2"]:
            for kk in KS:
                pnl, tt = trade(ev, f, h, kk, cost, ev["price"].astype(np.float64))
                s = trade_summary(pnl, tt, boot=(cost != "C0"))
                r["trade"][f"{cost}_k{kk}"] = {a: (b.tolist() if hasattr(b, "tolist") else b) for a, b in s.items()}
        results[f"{name}{h}"] = r
        c1 = "  ".join(f"k{kk}: n={r['trade'][f'C1_k{kk}']['n']} {r['trade'][f'C1_k{kk}']['mean']:+.3f}"
                       + (f" [{r['trade'][f'C1_k{kk}']['ci'][0]:+.2f},{r['trade'][f'C1_k{kk}']['ci'][1]:+.2f}]" if 'ci' in r['trade'][f'C1_k{kk}'] else "") for kk in KS)
        print(f"{name:5s} h={h:3d} R2={r['r2']*100:+.3f}% [{r['r2_ci'][0]*100:+.3f},{r['r2_ci'][1]*100:+.3f}]"
              + (f" gain {r['gain']*100:+.3f}% [{r['gain_ci'][0]*100:+.3f},{r['gain_ci'][1]*100:+.3f}]" if 'gain' in r else "")
              + f"\n      C1 {c1}", flush=True)
if not TEST:
    for h in HS:
        best = max(["ridge", "lgb", "nn", "blend"], key=lambda n: results[f"{n}{h}"]["r2"])
        kb = max(KS, key=lambda kk: results[f"{best}{h}"]["trade"][f"C1_k{kk}"]["mean"] if results[f"{best}{h}"]["trade"][f"C1_k{kk}"]["n"] >= 50 else -9)
        choice[f"model{h}"], choice[f"k{h}"] = best, kb
    json.dump(choice, open(f"{RES}/m1_choices.json", "w"), indent=1)
    print("choices:", choice)
else:
    verdict = {}
    for h in HS:
        n, kk = choice[f"model{h}"], choice[f"k{h}"]
        r = results[f"{n}{h}"]
        c1, c2 = r["trade"][f"C1_k{kk}"], r["trade"][f"C2_k{kk}"]
        verdict[h] = {"model": n, "k": kk, "r2": r["r2"], "r2_ci": r["r2_ci"], "gain": r.get("gain"), "gain_ci": r.get("gain_ci"),
                      "C1": c1, "C2": c2,
                      "WM2": bool(c1["n"] >= 500 and c1.get("ci", [-1])[0] > 0),
                      "WM3": bool(c2["n"] >= 500 and c2.get("ci", [-1])[0] > 0)}
        print(f"SEALED h={h}: {n} k={kk} R2 {r['r2']*100:+.3f}% C1 n={c1['n']} {c1['mean']:+.3f} {c1.get('ci')}  WM2={verdict[h]['WM2']}  WM3={verdict[h]['WM3']}")
    results["verdict"] = verdict
tag = "test" if TEST else "val"
json.dump(results, open(f"{RES}/m1_{tag}.json", "w"), indent=1, default=float)
np.savez(f"/data/preds_m1_{tag}.npz", **preds)
print(f"done {time.time()-t0:.0f}s")
