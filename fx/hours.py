"""Addendum J: hourly decisions, 3-hour target, trained on 2003-2019. Can a model beat the fixed session rule?

Usage: python fx/hours.py   (validation choices and the single test run happen in one go; choices come from validation only)
"""
import os, json, numpy as np, polars as pl, lightgbm as lgb, torch, torch.nn as nn
from common import r2, boot_days, _pick

D = "/data/m1"; RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PAIRS = ["GBPUSD", "USDJPY", "USDCHF", "EURGBP", "EURJPY"]
T0 = int(np.datetime64("2003-01-01", "s").astype(np.int64)); T1 = int(np.datetime64("2026-12-01", "s").astype(np.int64))
N = (T1 - T0) // 60
H = 3 * 60                                                # target horizon, minutes
torch.set_num_threads(4)


def side(p, s):
    fs = [f"{D}/{p}_{y}_{s}.csv.gz" for y in range(2003, 2027) if os.path.exists(f"{D}/{p}_{y}_{s}.csv.gz")]
    df = pl.concat([pl.read_csv(f) for f in fs])
    i = (df["timestamp"].to_numpy() // 1000 - T0) // 60
    ok = (i >= 0) & (i < N)
    o, c = np.full(N, np.nan), np.full(N, np.nan)
    o[i[ok]], c[i[ok]] = df["open"].to_numpy()[ok], df["close"].to_numpy()[ok]
    return o, c


def ffill(a):
    idx = np.where(np.isfinite(a), np.arange(len(a)), 0); np.maximum.accumulate(idx, out=idx); return a[idx]


bo, bc = side("EURUSD", "bid"); ao, ac = side("EURUSD", "ask")
mid = ffill((bc + ac) / 2) * 1e4; spr = ffill(ac - bc) * 1e4
r1 = np.nan_to_num(np.diff(mid, prepend=mid[0])); csq = np.cumsum(r1 ** 2)
# decision at minute index m = top of each hour; features use closes of bars before m (bar m-1 closes at the decision)
m = np.arange(73 * 60, N - H - 2, 60)
tt = T0 + m * 60
dow = ((tt // 86400) + 3) % 7
ok = (dow < 5) & np.isfinite(bc[m - 1]) & np.isfinite(bo[m]) & np.isfinite(ao[m]) & np.isfinite(bo[m + H]) & np.isfinite(ao[m + H])
m, tt, dow = m[ok], tt[ok], dow[ok]
F, names = [], []
def add(n, v): names.append(n); F.append(np.asarray(v, np.float32))
hour = (tt % 86400) // 3600
for h in range(24): add(f"h{h}", hour == h)
for d in range(5): add(f"d{d}", dow == d)
for L in [1, 3, 6, 12, 24, 72]: add(f"ret_{L}h", mid[m - 1] - mid[m - 1 - L * 60])
for L in [3, 24]: add(f"rv_{L}h", np.sqrt((csq[m - 1] - csq[m - 1 - L * 60]) / (L * 60)))
add("spr", spr[m - 1])
for p in PAIRS:
    o, c = side(p, "bid"); lm = np.log(ffill(c)) * 1e4
    for L in [1, 3, 24]: add(f"{p}_{L}h", lm[m - 1] - lm[m - 1 - L * 60])
X = np.nan_to_num(np.stack(F, 1))
y = ((bo[m + H] + ao[m + H]) - (bo[m] + ao[m])) / 2 * 1e4          # mid move entry-to-exit (minute opens)
lng = (bo[m + H] - ao[m]) * 1e4; sht = (bo[m] - ao[m + H]) * 1e4
cost_now = (ao[m] - bo[m]) * 1e4
ts = lambda s: int(np.datetime64(s, "s").astype(np.int64))
split = {"train": tt < ts("2019-12-31"), "val": (tt >= ts("2020-01-01")) & (tt < ts("2021-12-31")),
         "trainval": tt < ts("2021-12-31"), "test": (tt >= ts("2022-07-11")) & (tt < ts("2026-11-20"))}
print(f"{len(m):,} hourly decisions, {X.shape[1]} features", flush=True)


def fit_predict(trm, evm, choice=None):
    Xt, yt = X[trm], np.clip(y[trm], -60, 60)
    out = {}
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    Z = (Xt - mu) / sd
    w = np.linalg.solve(Z.T @ Z / len(Z) + 1e-2 * np.eye(Z.shape[1]), Z.T @ (yt - yt.mean()) / len(Z))
    out["ridge"] = ((X[evm] - mu) / sd) @ w + yt.mean()
    params = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_data_in_leaf=500, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, num_threads=4, verbose=-1)
    if choice is None:
        mdl = lgb.train(params, lgb.Dataset(Xt, yt), 2000, valid_sets=[lgb.Dataset(X[evm], y[evm])],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
        it = mdl.best_iteration
    else:
        it = choice["lgb_iters"]; mdl = lgb.train(params, lgb.Dataset(Xt, yt), it)
    out["lgb"] = mdl.predict(X[evm], num_iteration=it)
    preds, steps = [], []
    for seed in range(5):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        xt = torch.from_numpy(((Xt - mu) / sd).astype(np.float32)); ytt = torch.from_numpy((yt / 10).astype(np.float32))
        xe = torch.from_numpy(((X[evm] - mu) / sd).astype(np.float32))
        best, best_state, best_ep = -1e9, None, 0
        n_ep = 30 if choice is None else choice["nn_epochs"]
        for ep in range(n_ep):
            perm = torch.randperm(len(xt))
            for i in range(0, len(perm), 512):
                b = perm[i:i + 512]; loss = ((net(xt[b]).squeeze(1) - ytt[b]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            if choice is None:
                net.eval(); p = net(xe).squeeze(1).detach().numpy() * 10; net.train()
                sc = r2(y[evm], p)
                if sc > best: best, best_ep, best_state = sc, ep + 1, {k: v.clone() for k, v in net.state_dict().items()}
        if best_state is not None: net.load_state_dict(best_state)
        net.eval(); preds.append(net(xe).squeeze(1).detach().numpy() * 10); steps.append(best_ep)
    out["nn"] = np.mean(preds, 0)
    out["blend"] = (out["lgb"] + out["nn"]) / 2
    return out, {"lgb_iters": int(it), "nn_epochs": int(round(np.mean(steps))) if choice is None else choice["nn_epochs"]}


def trade(sel, f, k):
    idx = np.nonzero(sel)[0]
    sig = np.where(f > k * cost_now[idx], 1, np.where(f < -k * cost_now[idx], -1, 0)).astype(np.int8)
    take = _pick(tt[idx], sig, H * 60)
    s = sig[take]; j = idx[take]
    return np.where(s > 0, lng[j], sht[j]), tt[j], s


val, choice = fit_predict(split["train"], split["val"])
res = {"choice": choice}
best_model = max(val, key=lambda k: r2(y[split["val"]], val[k]))
for k, f in val.items():
    print(f"val {k:6s} R2 {r2(y[split['val']], f)*100:+.3f}%  " + "  ".join(
        f"k{kk}: n={len(trade(split['val'], f, kk)[0])} {trade(split['val'], f, kk)[0].mean():+.2f}" for kk in [1, 2, 3, 5]), flush=True)
kbest = max([1, 2, 3, 5], key=lambda kk: (lambda p: p.mean() if len(p) >= 50 else -9)(trade(split["val"], val[best_model], kk)[0]))
choice.update(model=best_model, k=kbest); print("choices", choice, flush=True)

test, _ = fit_predict(split["trainval"], split["test"], choice)
f = test[best_model]
pnl, tp, sg = trade(split["test"], f, kbest)
ci = boot_days(tp, lambda i: pnl[i].mean(), 1000)
print(f"TEST {best_model} k={kbest}: R2 {r2(y[split['test']], f)*100:+.3f}%  trades {len(pnl)}  {pnl.mean():+.2f} pips/trade [{ci[0]:+.2f}, {ci[1]:+.2f}]  "
      f"WJ1={'PASS' if len(pnl) >= 200 and ci[0] > 0 else 'fail'}  long share {np.mean(sg > 0):.2f}", flush=True)
for k2, f2 in test.items():
    print(f"  (all models, test) {k2:6s} R2 {r2(y[split['test']], f2)*100:+.3f}%  k={kbest}: {(lambda r: f'n={len(r[0])} {r[0].mean():+.2f}')(trade(split['test'], f2, kbest))}")
# WJ2: daily P&L of the model vs the session rule
day = tp // 86400
te_days = np.unique(tt[split["test"]] // 86400)
mod_d = np.array([pnl[day == d].sum() for d in te_days])
sess = {}
for i in np.nonzero(split["test"] & (hour == 9))[0]:
    sess[tt[i] // 86400] = sht[i]                         # sell 09:00, buy back 12:00 (3 h) = the session rule
ses_d = np.array([sess.get(d, 0.0) for d in te_days])
diff = mod_d - ses_d
rng = np.random.default_rng(0); wk = (te_days + 3) // 7; u, iv = np.unique(wk, return_inverse=True)
s_, c_ = np.bincount(iv, diff), np.bincount(iv)
bs = [(lambda kk: s_[kk].sum() / c_[kk].sum())(rng.integers(0, len(u), len(u))) for _ in range(2000)]
c2 = np.percentile(bs, [2.5, 97.5])
print(f"WJ2: model {mod_d.mean():+.2f} vs session rule {ses_d.mean():+.2f} pips/day, difference {diff.mean():+.2f} [{c2[0]:+.2f}, {c2[1]:+.2f}]  "
      f"WJ2={'PASS' if c2[0] > 0 else 'fail'}", flush=True)
json.dump({"choice": choice, "test_trades": int(len(pnl)), "test_mean": float(pnl.mean()), "test_ci": list(map(float, ci)),
           "model_per_day": float(mod_d.mean()), "session_per_day": float(ses_d.mean()), "diff_ci": list(map(float, c2))},
          open(f"{RES}/hours.json", "w"), indent=1)
