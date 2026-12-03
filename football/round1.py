"""Round 1: ratings baselines.

  elo     Elo difference (with the division's home edge) through an ordered logit
  dc      online Dixon-Coles: attack/defence ratings on goals, Poisson score grid with the
          low-score correction, then a 3-way logistic recalibration
Rating speeds are picked on the validation season, then frozen.
"""
import os
import sys

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

import evaluate as ev
from pipeline import OUT, Setup
from ratings import elo_ratings, poisson_ratings, score_probs


def ordered_logit_fit(z, y):
    def nll(t):
        b, c1, gap = t[0], t[1], np.exp(t[2])
        s = lambda v: 1.0 / (1.0 + np.exp(-v))
        pa = s(c1 - b * z)
        pd_ = s(c1 + gap - b * z) - pa
        ph = 1.0 - pa - pd_
        p = np.stack([ph, pd_, pa], 1)
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()
    r = minimize(nll, np.array([1.0, -0.5, 0.0]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 2000})
    return r.x


def ordered_logit_predict(t, z):
    b, c1, gap = t[0], t[1], np.exp(t[2])
    s = lambda v: 1.0 / (1.0 + np.exp(-v))
    pa = s(c1 - b * z)
    pd_ = s(c1 + gap - b * z) - pa
    return np.stack([1.0 - pa - pd_, pd_, pa], 1)


def elo_model(S, k):
    e = elo_ratings(S.m, k=k)
    z = (e["elo_h"] + e["elo_hfa"] - e["elo_a"]) / 400.0

    def fp(tr, te, name):
        return ordered_logit_predict(ordered_logit_fit(z[tr], S.y[tr]), z[te])
    return ev.walk_forward(fp, S.season, S.played & S.top)


def dc_model(S, k, rho):
    r = poisson_ratings(S.m, S.m["hg"], S.m["ag"], k=k)
    raw = score_probs(r["lam_h"], r["lam_a"], rho=rho)
    L = np.log(np.clip(raw, 1e-9, 1))

    def fp(tr, te, name):
        lr = LogisticRegression(C=10.0, max_iter=500)
        lr.fit(L[tr], S.y[tr])
        return lr.predict_proba(L[te])
    return ev.walk_forward(fp, S.season, S.played & S.top), raw


def main():
    S = Setup()
    os.makedirs(OUT, exist_ok=True)
    _, mk, ll = S.best_market()
    print("market close log loss on test by de-vig:", {k: round(v, 5) for k, v in ll.items()}, flush=True)
    res = os.path.join(OUT, "results.json")
    preds = {}

    def vll(P):
        k = S.scope & (S.season == ev.VALID)
        return ev.logloss_each(P[k], S.y[k]).mean()

    best = None
    for k in (10, 14, 18, 24, 30):
        P = elo_model(S, k)
        print("  elo k=%d valid ll %.4f" % (k, vll(P)), flush=True)
        if best is None or vll(P) < best[0]:
            best = (vll(P), k, P)
    r = ev.report("r1_elo", best[2], S.y, S.season, S.scope, mk, {"k": best[1]})
    ev.show(r); ev.save_result(res, r); preds["r1_elo"] = best[2]

    best = None
    for k in (0.012, 0.018, 0.025, 0.035, 0.05):
        for rho in (0.0, -0.06, -0.12):
            P, _ = dc_model(S, k, rho)
            print("  dc k=%.3f rho=%.2f valid ll %.4f" % (k, rho, vll(P)), flush=True)
            if best is None or vll(P) < best[0]:
                best = (vll(P), k, rho, P)
    r = ev.report("r1_dixon_coles", best[3], S.y, S.season, S.scope, mk, {"k": best[1], "rho": best[2]})
    ev.show(r); ev.save_result(res, r); preds["r1_dixon_coles"] = best[3]
    np.savez_compressed(os.path.join(OUT, "preds_round1.npz"), mid=S.m["mid"].to_numpy(), **preds)


if __name__ == "__main__":
    main()
