"""Round 2: gradient boosting (LightGBM) on the feature table.

  r2_gbm_pure        no odds anywhere in the inputs
  r2_gbm_lineups     the same plus the confirmed starting lineups (when the lineup table exists)
  market_recal       the closing odds put through a 3-way logistic recalibration (a control:
                     anything that "beats the market" has to beat this too)
  r2_gbm_market      pure features plus the closing odds as three more columns
  r2_gbm_resid       boosting that STARTS from the closing odds and may only learn corrections to
                     them (the odds are the initial score). If football data adds nothing, the
                     validation season picks next to no trees and this equals the odds.

Settings are picked on the validation season (early stopping there gives the number of trees),
then every test season is predicted by a model refitted on all earlier seasons.
"""
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import evaluate as ev
import features
from pipeline import DATA, OUT, Setup

GRID = [
    dict(num_leaves=8, min_child_samples=200, learning_rate=0.02, colsample_bytree=0.4, reg_lambda=10.0),
    dict(num_leaves=16, min_child_samples=150, learning_rate=0.02, colsample_bytree=0.4, reg_lambda=10.0),
    dict(num_leaves=6, min_child_samples=300, learning_rate=0.02, colsample_bytree=0.3, reg_lambda=20.0),
    dict(num_leaves=24, min_child_samples=100, learning_rate=0.015, colsample_bytree=0.5, reg_lambda=5.0),
    dict(num_leaves=4, min_child_samples=400, learning_rate=0.03, colsample_bytree=0.5, reg_lambda=20.0),
]
SEEDS = (0, 1, 2)


def gbm(params, n_trees, seed):
    return lgb.LGBMClassifier(objective="multiclass", n_estimators=n_trees, subsample=0.8, subsample_freq=1,
                              verbose=-1, n_jobs=4, random_state=seed, **params)


def tune(S, X, cols, eligible, tag):
    """Pick settings and the number of trees on the validation season."""
    tr = np.where((S.season >= ev.TRAIN_FROM) & (S.season < ev.VALID) & eligible)[0]
    va = np.where((S.season == ev.VALID) & S.scope)[0]
    best = None
    for g in GRID:
        mdl = gbm(g, 3000, 0)
        mdl.fit(X.iloc[tr][cols], S.y[tr], eval_set=[(X.iloc[va][cols], S.y[va])],
                callbacks=[lgb.early_stopping(150, verbose=False)])
        ll, it = mdl.best_score_["valid_0"]["multi_logloss"], mdl.best_iteration_
        print("  %s %s -> valid %.4f at %d trees" % (tag, g, ll, it), flush=True)
        if best is None or ll < best[0]:
            best = (ll, g, it)
    return best[1], int(best[2] * 1.1)


def run_gbm(S, X, cols, eligible, tag):
    g, n_trees = tune(S, X, cols, eligible, tag)
    imp = np.zeros(len(cols))

    def fp(tr, te, name):
        P = np.zeros((len(te), 3))
        for seed in SEEDS:
            mdl = gbm(g, n_trees, seed)
            mdl.fit(X.iloc[tr][cols], S.y[tr])
            P += mdl.predict_proba(X.iloc[te][cols]) / len(SEEDS)
            if name == "test%d" % ev.TEST[0]:
                imp[:] += mdl.booster_.feature_importance("gain")
        return P
    P = ev.walk_forward(fp, S.season, eligible)
    top = sorted(zip(imp, cols), reverse=True)[:25]
    return P, {"params": g, "trees": n_trees, "top_features": [c for _, c in top]}


RESID_GRID = [
    dict(num_leaves=4, min_child_samples=400, learning_rate=0.01, colsample_bytree=0.4, reg_lambda=30.0),
    dict(num_leaves=6, min_child_samples=300, learning_rate=0.01, colsample_bytree=0.4, reg_lambda=20.0),
    dict(num_leaves=8, min_child_samples=200, learning_rate=0.01, colsample_bytree=0.3, reg_lambda=20.0),
]


def run_resid(S, X, cols, base, eligible, tag):
    """Boosting on top of the market: init_score = log market probability, trees learn the rest."""
    L = np.log(np.clip(base, 1e-9, 1))
    ok = np.isfinite(L).all(1)

    def fit(params, tr, n_trees, seed, va=None):
        p = dict(objective="multiclass", num_class=3, bagging_fraction=0.8, bagging_freq=1, verbose=-1,
                 num_threads=4, seed=seed, **{{"colsample_bytree": "feature_fraction", "reg_lambda": "lambda_l2",
                                              "min_child_samples": "min_data_in_leaf"}.get(k, k): v for k, v in params.items()})
        d = lgb.Dataset(X.iloc[tr][cols], S.y[tr], init_score=L[tr])
        if va is None:
            return lgb.train(p, d, n_trees), None
        dv = lgb.Dataset(X.iloc[va][cols], S.y[va], init_score=L[va], reference=d)
        b = lgb.train(p, d, n_trees, valid_sets=[dv], callbacks=[lgb.early_stopping(200, verbose=False)])
        return b, (b.best_score["valid_0"]["multi_logloss"], b.best_iteration)

    def predict(b, idx):
        z = b.predict(X.iloc[idx][cols], raw_score=True) + L[idx]
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    tr = np.where((S.season >= ev.TRAIN_FROM) & (S.season < ev.VALID) & eligible & ok)[0]
    va = np.where((S.season == ev.VALID) & S.scope & ok)[0]
    base_ll = float(ev.logloss_each(base[va], S.y[va]).mean())
    best = None
    for g in RESID_GRID:
        _, (ll, it) = fit(g, tr, 2000, 0, va)
        print("  %s %s -> valid %.4f at %d trees (odds alone %.4f)" % (tag, g, ll, it, base_ll), flush=True)
        if best is None or ll < best[0]:
            best = (ll, g, it)
    g, n_trees = best[1], max(int(best[2]), 1)

    def fp(tr_idx, te_idx, name):
        tr_idx = tr_idx[ok[tr_idx]]
        out = np.full((len(te_idx), 3), np.nan)
        good = ok[te_idx]
        P = np.zeros((int(good.sum()), 3))
        for seed in SEEDS:
            b, _ = fit(g, tr_idx, n_trees, seed)
            P += predict(b, te_idx[good]) / len(SEEDS)
        out[good] = P
        return out
    return ev.walk_forward(fp, S.season, eligible), {"params": g, "trees": n_trees, "valid_odds_alone": base_ll}


def recal(S, base, extra=None):
    """3-way logistic regression on log probabilities (plus extra columns), walk-forward."""
    L = np.log(np.clip(base, 1e-9, 1))
    Z = L if extra is None else np.hstack([L, extra])
    ok = np.isfinite(Z).all(1)

    def fp(tr, te, name):
        tr = tr[ok[tr]]
        lr = LogisticRegression(C=1.0, max_iter=1000)
        lr.fit(Z[tr], S.y[tr])
        out = np.full((len(te), 3), np.nan)
        good = ok[te]
        out[good] = lr.predict_proba(Z[te][good])
        return out
    return ev.walk_forward(fp, S.season, S.scope)


def main_v2():
    """Round 2b: the lineup model with position-split values and player form (lineups.py --v2)."""
    S = Setup()
    res = os.path.join(OUT, "results.json")
    _, mk, _ = S.best_market()
    LU = pd.read_parquet(os.path.join(DATA, "lineup_features_v2.parquet"))
    X = S.X.merge(LU, on="mid", how="left")
    cols = features.pure_columns(S.X) + [c for c in LU.columns if c != "mid"]
    P, info = run_gbm(S, X, cols, S.played & (S.m["tier"].to_numpy() <= 2), "lineups_v2")
    r = ev.report("r2_gbm_lineups_v2", P, S.y, S.season, S.scope, mk, info)
    ev.show(r); ev.save_result(res, r)
    np.savez_compressed(os.path.join(OUT, "preds_round2b.npz"), mid=S.m["mid"].to_numpy(), r2_gbm_lineups_v2=P)


def main():
    S = Setup()
    os.makedirs(OUT, exist_ok=True)
    res = os.path.join(OUT, "results.json")
    best_name, mk, ll = S.best_market()
    X = S.X.copy()
    preds = {}
    elig_all = S.played & (S.m["tier"].to_numpy() <= 2)

    pure = features.pure_columns(X)
    P, info = run_gbm(S, X, pure, elig_all, "pure")
    r = ev.report("r2_gbm_pure", P, S.y, S.season, S.scope, mk, info)
    ev.show(r); ev.save_result(res, r); preds["r2_gbm_pure"] = P

    lu_path = os.path.join(DATA, "lineup_features.parquet")
    if os.path.exists(lu_path):
        LU = pd.read_parquet(lu_path)
        X = X.merge(LU, on="mid", how="left")
        lu_cols = [c for c in LU.columns if c != "mid"]
        P, info = run_gbm(S, X, pure + lu_cols, elig_all, "lineups")
        r = ev.report("r2_gbm_lineups", P, S.y, S.season, S.scope, mk, info)
        ev.show(r); ev.save_result(res, r); preds["r2_gbm_lineups"] = P
        cols_best = pure + lu_cols
    else:
        cols_best = pure

    P = recal(S, S.market["prop"])
    r = ev.report("market_recal", P, S.y, S.season, S.scope, mk)
    ev.show(r); ev.save_result(res, r); preds["market_recal"] = P

    mcols = []
    for j, s in enumerate("hda"):
        X["mk_" + s] = np.log(np.clip(S.market["prop"][:, j], 1e-9, 1))
        mcols.append("mk_" + s)
    P, info = run_gbm(S, X, cols_best + mcols, S.scope, "market")
    r = ev.report("r2_gbm_market", P, S.y, S.season, S.scope, mk, info)
    ev.show(r); ev.save_result(res, r); preds["r2_gbm_market"] = P

    P, info = run_resid(S, X, cols_best, S.market["prop"], S.scope, "resid")
    r = ev.report("r2_gbm_resid", P, S.y, S.season, S.scope, mk, info)
    ev.show(r); ev.save_result(res, r); preds["r2_gbm_resid"] = P

    np.savez_compressed(os.path.join(OUT, "preds_round2.npz"), mid=S.m["mid"].to_numpy(), **preds)


if __name__ == "__main__":
    main_v2() if "--v2" in sys.argv else main()
