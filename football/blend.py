"""Blends: a log-linear pool of probability sources, fitted walk-forward.

    p_k  is proportional to  exp( sum_j w_j * log p_jk + b_k )        (b_home = 0, w_j >= 0)

One weight per source and two intercepts, so a blend of the market and one model has four
numbers to fit. Each season is predicted by a pool fitted on the earlier seasons only, using
the walk-forward predictions the rounds saved (stack seasons, validation, earlier test seasons).

  blend_pure       every model that sees no odds
  blend_lineups    the same without / with the lineup models, to show what lineups add
  market_recal     the closing odds through the same pool (the control)
  stack_market     closing odds + the best pure blend: PREREG line 3
The market column is matched by source: rows whose closing odds are Pinnacle's are stacked with
a pool fitted on Pinnacle rows, rows with only the market average on a pool fitted on averages.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

import data
import evaluate as ev
from pipeline import OUT, Setup

FIRST = 2019            # first season with walk-forward predictions


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def pool_predict(theta, Ls):
    k = len(Ls)
    w = _softplus(theta[:k])
    z = sum(w[j] * Ls[j] for j in range(k))
    z = z + np.array([0.0, theta[k], theta[k + 1]])
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def pool_fit(Ls, y, l2=1e-4):
    k = len(Ls)

    def nll(theta):
        p = pool_predict(theta, Ls)
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean() + l2 * (theta ** 2).sum()
    x0 = np.concatenate([np.full(k, 0.5413 if k == 1 else -0.5), [0.0, 0.0]])   # softplus(0.5413) = 1
    r = minimize(nll, x0, method="L-BFGS-B")
    return r.x


def walk_pool(sources, y, season, ok, seasons=None, min_rows=1500):
    """sources: list of (n,3) probability arrays. Returns (P, weights by season)."""
    Ls = [np.log(np.clip(s, 1e-9, 1)) for s in sources]
    good = ok & np.all([np.isfinite(L).all(1) for L in Ls], 0) & (y >= 0)
    P = np.full((len(y), 3), np.nan)
    W = {}
    for s in (seasons or [ev.VALID] + ev.TEST):
        tr = good & (season >= FIRST) & (season < s)
        te = good & (season == s)
        if tr.sum() < min_rows or te.sum() == 0:
            continue
        th = pool_fit([L[tr] for L in Ls], y[tr])
        P[te] = pool_predict(th, [L[te] for L in Ls])
        W[int(s)] = [round(float(v), 3) for v in _softplus(th[:len(Ls)])] + [round(float(v), 3) for v in th[len(Ls):]]
    return P, W


def load_preds():
    P = {}
    for r in ("1", "2", "2b", "3", "3b"):
        p = os.path.join(OUT, "preds_round%s.npz" % r)
        if os.path.exists(p):
            z = np.load(p)
            for k in z.files:
                if k != "mid":
                    P[k] = z[k]
    return P


def market_by_source(S, method):
    """Closing probabilities per source, and which source the registered baseline uses per row."""
    m = S.m
    out = {}
    for name in ("psc", "avgc", "bfec", "maxc", "b365c", "avg", "ps", "b365"):
        o = m[data.odds_cols(name)].to_numpy(dtype=float)
        ok = np.isfinite(o).all(1) & (o > 1.0).all(1)
        p = np.full((len(m), 3), np.nan)
        if ok.any():
            p[ok] = data.devig(o[ok], method)
        out[name] = p
    _, src = data.market_probs(m, S.close_order, method)
    return out, src


def stack_with_market(S, model, method, y, season, scope):
    """Closing odds + model, pool fitted per odds source. Also returns the control (odds alone)."""
    by, src = market_by_source(S, method)
    P = np.full((len(y), 3), np.nan)
    C = np.full((len(y), 3), np.nan)
    W = {}
    for name in ("psc", "avgc"):
        rows = src == name
        if not rows.any():
            continue
        avail = scope | (S.top & (y >= 0))          # train on every top-division row that has this source
        p, w = walk_pool([by[name], model], y, season, avail)
        c, _ = walk_pool([by[name]], y, season, avail)
        P[rows], C[rows] = p[rows], c[rows]
        W[name] = w
    return P, C, W


def main():
    S = Setup(verbose=False)
    y, season, scope = S.y, S.season, S.scope
    best, mk, ll = S.best_market()
    res = os.path.join(OUT, "results.json")
    P = load_preds()
    pure_all = [k for k in ("r1_elo", "r1_dixon_coles", "r2_gbm_pure", "r2_gbm_lineups", "r2_gbm_lineups_v2", "r3_nn_tab", "r3_nn_full", "r3_nn_profiles_v2") if k in P]
    no_lu = [k for k in pure_all if k in ("r1_elo", "r1_dixon_coles", "r2_gbm_pure")]
    sets = {"blend_pure_no_lineups": no_lu, "blend_pure_all": pure_all,
            "blend_gbm_nn": [k for k in pure_all if k in ("r2_gbm_lineups", "r2_gbm_lineups_v2", "r3_nn_tab", "r3_nn_profiles_v2")]}
    out = {}
    for name, keys in sets.items():
        if len(keys) < 2:
            continue
        # the nets exist from 2021 on: a pool that includes them is fitted on 2021 onwards
        B, W = walk_pool([P[k] for k in keys], y, season, S.top & (y >= 0))
        r = ev.report(name, B, y, season, scope, mk, {"sources": keys, "weights": W})
        ev.show(r); ev.save_result(res, r); out[name] = B
        print("   weights", W, flush=True)

    # the pure signal that goes on: lowest validation log loss among single models and blends
    cand = dict({k: P[k] for k in pure_all}, **out)
    kv = scope & (season == ev.VALID)
    vll = {k: float(ev.logloss_each(v[kv & np.isfinite(v).all(1)], y[kv & np.isfinite(v).all(1)]).mean()) for k, v in cand.items()}
    pure_name = min(vll, key=vll.get)
    print("validation log loss:", {k: round(v, 4) for k, v in sorted(vll.items(), key=lambda x: x[1])}, flush=True)
    print("best pure signal on validation:", pure_name, flush=True)

    Pm, C, W = stack_with_market(S, cand[pure_name], best, y, season, scope)
    r = ev.report("market_recal_pool", C, y, season, scope, mk)
    ev.show(r); ev.save_result(res, r)
    r = ev.report("stack_market_plus_model", Pm, y, season, scope, mk, {"pure_signal": pure_name, "weights": W, "devig": best})
    k = scope & np.isin(season, ev.TEST) & np.isfinite(Pm).all(1) & np.isfinite(C).all(1)
    r["test_vs_recal"] = ev.boot_diff(Pm[k], C[k], y[k])
    ev.show(r); ev.save_result(res, r)
    print("   weights (market, model, draw, away):", W, flush=True)
    print("   stack vs recalibrated odds on test: %+.4f [%+.4f, %+.4f]" % (
        r["test_vs_recal"]["diff"], r["test_vs_recal"]["lo"], r["test_vs_recal"]["hi"]), flush=True)
    np.savez_compressed(os.path.join(OUT, "preds_blend.npz"), mid=S.m["mid"].to_numpy(), pure=cand[pure_name],
                        stack=Pm, market=mk, market_recal=C, **out)
    json.dump({"pure": pure_name, "devig": best, "valid_ll": vll}, open(os.path.join(OUT, "blend_choice.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
