"""Exploratory checks on the Polymarket prices. NOT pre-registered: these describe the test period,
they do not prove anything about the future. Anything promising here needs its own forward test.

  A  how sharp the Polymarket price is, by league, by money traded, and by time before kickoff
  B  calibration: does a price of 0.30 win 30% of the time, by outcome and price band
  C  lineup news: does the price move the way the lineup model says, and how early
  D  does the model add anything to the Polymarket price itself (cross-validated pool)
Writes results/explore.json and prints the tables.
"""
import json
import os

import numpy as np
import pandas as pd

import data
import evaluate as ev
from blend import load_preds, market_by_source, pool_fit, pool_predict
from pipeline import DATA, OUT, Setup

FEE = 0.05


def norm(pm, mnt):
    p = pm[["p%d_h" % mnt, "p%d_d" % mnt, "p%d_a" % mnt]].to_numpy(dtype=float)
    return p / p.sum(1, keepdims=True)


def ll(p, y):
    return float(ev.logloss_each(p, y).mean())


def main():
    S = Setup(verbose=False)
    y_all, season = S.y, S.season
    choice = json.load(open(os.path.join(OUT, "blend_choice.json")))
    by, src = market_by_source(S, choice["devig"])
    _, mk, _ = S.best_market()
    P = load_preds()
    z = np.load(os.path.join(OUT, "preds_blend.npz"))
    pm_all = pd.read_parquet(os.path.join(DATA, "pm_matches.parquet"))
    out = {}

    def clean(pm):
        price = pm[["p10_h", "p10_d", "p10_a"]].to_numpy(dtype=float)
        yy = y_all[pm["mid"].to_numpy()]
        return pm[np.isfinite(price).all(1) & (pm["kick_gap_min"].abs() <= 5).to_numpy() & (yy >= 0) & (pm["pm_y"].to_numpy() == yy)]

    pm = clean(pm_all[pm_all["div"].isin(data.TOP)])
    mid = pm["mid"].to_numpy()
    y = y_all[mid]
    q10 = norm(pm, 10)
    close = mk[mid]

    # ------------------------------------------------------------------ A
    print("A. Polymarket 10 minutes before kickoff against the bookmakers' closing odds (log loss, lower is better)")
    print("   %-22s %5s  %-10s %-8s  %s" % ("group", "n", "polymarket", "closing", "polymarket minus closing [95%]"))
    A = {}

    def line(label, k):
        if k.sum() < 80:
            return
        d = ev.boot_diff(q10[k], close[k], y[k])
        A[label] = {"n": int(k.sum()), "pm": ll(q10[k], y[k]), "close": ll(close[k], y[k]), **d}
        print("   %-22s %5d  %.4f     %.4f    %+.4f [%+.4f, %+.4f]" % (label, k.sum(), A[label]["pm"], A[label]["close"], d["diff"], d["lo"], d["hi"]))
    line("all", np.ones(len(pm), bool))
    for dv in data.TOP:
        line(data.LEAGUE_NAMES[dv], (pm["div"] == dv).to_numpy())
    vol = pm["event_volume"].astype(float).to_numpy()
    qs = np.nanquantile(vol, [0.25, 0.5, 0.75])
    for lab, k in (("volume: lowest quarter", vol <= qs[0]), ("volume: second quarter", (vol > qs[0]) & (vol <= qs[1])),
                   ("volume: third quarter", (vol > qs[1]) & (vol <= qs[2])), ("volume: top quarter", vol > qs[2])):
        line(lab, k)
    print("   volume quartiles in dollars: %s" % [int(v) for v in qs])
    for s in (2024, 2025, 2026):
        line("season %d/%02d" % (s, (s + 1) % 100), (pm["season"] == s).to_numpy())
    out["A_by_group"] = A

    print("\n   by time before kickoff, same matches each row (pre-match average odds are a day or two old)")
    T = {}
    cols = [m_ for m_ in (1440, 120, 90, 75, 60, 45, 30, 20, 10, 5, 0)]
    have = np.all([np.isfinite(pm[["p%d_h" % m_, "p%d_d" % m_, "p%d_a" % m_]].to_numpy(dtype=float)).all(1) for m_ in cols], 0)
    pre = by["avg"][mid]
    have &= np.isfinite(pre).all(1)
    print("   n = %d;  closing odds %.4f;  pre-match average odds %.4f" % (have.sum(), ll(close[have], y[have]), ll(pre[have], y[have])))
    for m_ in cols:
        q = norm(pm, m_)
        d = ev.boot_diff(q[have], close[have], y[have])
        T[m_] = {"ll": ll(q[have], y[have]), **d}
        print("   %5d min before: %.4f   minus closing %+.4f [%+.4f, %+.4f]" % (m_, T[m_]["ll"], d["diff"], d["lo"], d["hi"]))
    out["A_by_time"] = {"n": int(have.sum()), "close": ll(close[have], y[have]), "prematch_avg": ll(pre[have], y[have]), "pm": T}

    # ------------------------------------------------------------------ B
    print("\nB. Calibration of the 10-minute price (blind buying at price + 1 cent + today's fee)")
    price = pm[["p10_h", "p10_d", "p10_a"]].to_numpy(dtype=float)
    B = {}
    bands = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.65), (0.65, 0.8), (0.8, 1.0)]
    rng = np.random.default_rng(0)
    print("   %-6s %-10s %6s  %-6s %-6s  %s" % ("side", "band", "n", "price", "won", "return per $1 [95%]"))
    for j, side in enumerate(("home", "draw", "away", "any")):
        pr = price.ravel() if side == "any" else price[:, j]
        won = (np.arange(3)[None, :] == y[:, None]).ravel().astype(float) if side == "any" else (y == j).astype(float)
        grp = np.repeat(np.arange(len(y)), 3) if side == "any" else np.arange(len(y))
        for lo, hi in bands + [(0, 1.0)]:
            k = (pr >= lo) & (pr < hi)
            if k.sum() < 150:
                continue
            ex = pr[k] + 0.01
            cost = ex + FEE * ex * (1 - ex)
            prof = np.where(won[k] == 1, 1 / cost - 1, -1.0)
            u, inv = np.unique(grp[k], return_inverse=True)
            gp, gn = np.bincount(inv, weights=prof), np.bincount(inv)
            idx = rng.integers(0, len(u), (2000, len(u)))
            roi = gp[idx].sum(1) / gn[idx].sum(1)
            B["%s|%.2f-%.2f" % (side, lo, hi)] = {"n": int(k.sum()), "price": float(pr[k].mean()), "won": float(won[k].mean()),
                                                 "roi": float(prof.mean()), "lo": float(np.quantile(roi, 0.025)), "hi": float(np.quantile(roi, 0.975))}
            print("   %-6s %.2f-%.2f  %6d  %.3f  %.3f   %+6.1f%% [%+6.1f%%, %+6.1f%%]" % (
                side, lo, hi, k.sum(), pr[k].mean(), won[k].mean(), 100 * prof.mean(), 100 * np.quantile(roi, 0.025), 100 * np.quantile(roi, 0.975)))
    out["B_calibration"] = B

    # ------------------------------------------------------------------ C
    print("\nC. Lineup news. signal = (boosting with lineups) - (boosting without), home minus away probability")
    if "r2_gbm_lineups" in P and "r2_gbm_pure" in P:
        lu = pd.read_parquet(os.path.join(DATA, "lineup_features.parquet"))
        has = np.zeros(len(y_all), bool)
        has[lu.loc[(lu["lu_has_xi_h"] == 1) & (lu["lu_has_xi_a"] == 1), "mid"].to_numpy()] = True
        dlt = (P["r2_gbm_lineups"][mid, 0] - P["r2_gbm_lineups"][mid, 2]) - (P["r2_gbm_pure"][mid, 0] - P["r2_gbm_pure"][mid, 2])
        ha = lambda m_: norm(pm, m_)[:, 0] - norm(pm, m_)[:, 2]
        k = has[mid] & np.isfinite(dlt) & np.all([np.isfinite(ha(m_)) for m_ in (120, 90, 75, 60, 45, 30, 20, 10, 0)], 0)
        C = {"n": int(k.sum()), "signal_abs_mean": float(np.abs(dlt[k]).mean()), "signal_abs_p90": float(np.quantile(np.abs(dlt[k]), 0.9))}
        print("   matches with lineups and a full price path: %d;  mean |signal| %.3f, 90th percentile %.3f" % (k.sum(), C["signal_abs_mean"], C["signal_abs_p90"]))
        total = ha(10)[k] - ha(120)[k]
        print("   price move from 120 to 10 minutes before kickoff: mean |move| %.3f, 90th percentile %.3f" % (np.abs(total).mean(), np.quantile(np.abs(total), 0.9)))

        def slope(a, b):
            """Least-squares slope of b on a, with a bootstrap interval, and the correlation."""
            s = float((a * b).sum() / (a * a).sum())
            idx = rng.integers(0, len(a), (2000, len(a)))
            bs = (a[idx] * b[idx]).sum(1) / (a[idx] * a[idx]).sum(1)
            return s, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), float(np.corrcoef(a, b)[0, 1])
        d0 = dlt[k] - dlt[k].mean()
        print("   slope of the price move on the signal (1.0 = the market moves exactly as much as the model says)")
        C["moves"] = {}
        for a_, b_ in ((120, 90), (90, 75), (75, 60), (60, 45), (45, 30), (30, 20), (20, 10), (10, 0), (120, 10)):
            mv = ha(b_)[k] - ha(a_)[k]
            s, lo, hi, r = slope(d0, mv - mv.mean())
            C["moves"]["%d->%d" % (a_, b_)] = {"slope": s, "lo": lo, "hi": hi, "corr": r}
            print("     %3d -> %3d min: slope %+.3f [%+.3f, %+.3f]  correlation %+.3f" % (a_, b_, s, lo, hi, r))
        big = k.copy()
        big[k] = np.abs(dlt[k]) >= np.quantile(np.abs(dlt[k]), 0.9)
        sign = np.sign(dlt[big])
        print("   the 10%% of matches with the biggest lineup signal (n=%d, mean |signal| %.3f): price path in the signal's direction" % (big.sum(), np.abs(dlt[big]).mean()))
        C["big"] = {}
        for m_ in (90, 75, 60, 45, 30, 20, 10, 0):
            mv = (ha(m_)[big] - ha(120)[big]) * sign
            C["big"][m_] = float(mv.mean())
            print("     by %3d min: %+.4f" % (m_, mv.mean()))
        out["C_lineup_news"] = C

    # ------------------------------------------------------------------ D
    print("\nD. Does the model add to the Polymarket price? 5-fold pool, same folds for both")
    Dres = {}
    for name, M in (("pure_model", z["pure"]), ("stack_market_model", z["stack"]), ("closing_odds", mk), ("betfair_exch_close", by["bfec"])):
        X = M[mid]
        k = np.isfinite(X).all(1)
        idx = np.where(k)[0]
        fold = rng.permutation(len(idx)) % 5
        Lq, Lx = np.log(np.clip(q10[idx], 1e-9, 1)), np.log(np.clip(X[idx], 1e-9, 1))
        yy = y[idx]
        pa, pb = np.zeros((len(idx), 3)), np.zeros((len(idx), 3))
        w = []
        for f in range(5):
            tr, te = fold != f, fold == f
            th = pool_fit([Lq[tr]], yy[tr])
            pa[te] = pool_predict(th, [Lq[te]])
            th = pool_fit([Lq[tr], Lx[tr]], yy[tr])
            pb[te] = pool_predict(th, [Lq[te], Lx[te]])
            w.append(np.log1p(np.exp(th[:2])))
        d = ev.boot_diff(pb, pa, yy)
        w = np.mean(w, 0)
        Dres[name] = {"n": int(len(idx)), "pm_alone": ll(pa, yy), "pm_plus": ll(pb, yy), "weights": [float(w[0]), float(w[1])], **d}
        print("   + %-20s n=%d  Polymarket alone %.4f, with it %.4f, change %+.4f [%+.4f, %+.4f]  weights: price %.2f, added %.2f" % (
            name, len(idx), ll(pa, yy), ll(pb, yy), d["diff"], d["lo"], d["hi"], w[0], w[1]))
    out["D_adds_to_polymarket"] = Dres

    # ------------------------------------------------------------------ E
    # The other side of the long shots in B: buy NO on an outcome whose YES price is low.
    # NO price = 1 - YES price. "taker" pays 1 cent and today's fee; "at the midpoint, no fee" is what
    # a resting order filled at the midpoint would get (makers pay no fee); it ignores that resting
    # orders are filled more often when the price is about to move against them.
    print("\nE. Buying NO on long shots at 10 minutes (return per $1 staked)")
    Eno = {}
    rng = np.random.default_rng(0)
    for lo, hi in ((0.0, 0.10), (0.10, 0.20), (0.0, 0.20), (0.20, 0.35)):
        i, k = np.where((price >= lo) & (price < hi))
        p = price[i, k]
        lost = (y[i] != k)
        u, inv = np.unique(i, return_inverse=True)
        idx = rng.integers(0, len(u), (4000, len(u)))
        for lab, spread, fee in (("taker: 1 cent + fee", 0.01, FEE), ("at the midpoint, no fee", 0.0, 0.0)):
            no = 1.0 - p + spread
            cost = no + fee * no * (1.0 - no)
            prof = np.where(lost, 1.0 / cost - 1.0, -1.0)
            gp, gn = np.bincount(inv, weights=prof), np.bincount(inv)
            roi = gp[idx].sum(1) / gn[idx].sum(1)
            Eno["%.2f-%.2f|%s" % (lo, hi, lab)] = {"n": int(len(i)), "yes_price": float(p.mean()), "yes_won": float(1 - lost.mean()),
                                                  "roi": float(prof.mean()), "lo": float(np.quantile(roi, 0.025)), "hi": float(np.quantile(roi, 0.975))}
            print("   YES price %.2f-%.2f  %-24s n=%5d  price %.3f  won %.3f   %+5.2f%% [%+5.2f%%, %+5.2f%%]" % (
                lo, hi, lab, len(i), p.mean(), 1 - lost.mean(), 100 * prof.mean(), 100 * np.quantile(roi, 0.025), 100 * np.quantile(roi, 0.975)))
    out["E_no_on_longshots"] = Eno

    # ------------------------------------------------------------------ second divisions
    pm2 = clean(pm_all[~pm_all["div"].isin(data.TOP)])
    if len(pm2) > 100:
        mid2 = pm2["mid"].to_numpy()
        y2 = y_all[mid2]
        q2 = norm(pm2, 10)
        print("\nSecond divisions (not in the registered test): Polymarket at 10 minutes against closing odds")
        E = {}
        for name in ("psc", "avgc", "bfec", "avg"):
            c2 = by[name][mid2]
            k = np.isfinite(c2).all(1)
            if k.sum() < 100:
                continue
            d = ev.boot_diff(q2[k], c2[k], y2[k])
            E[name] = {"n": int(k.sum()), "pm": ll(q2[k], y2[k]), "book": ll(c2[k], y2[k]), **d}
            print("   %-5s n=%4d  polymarket %.4f  book %.4f  diff %+.4f [%+.4f, %+.4f]" % (name, k.sum(), E[name]["pm"], E[name]["book"], d["diff"], d["lo"], d["hi"]))
        print(pm2.groupby("div").agg(n=("mid", "size"), median_volume=("event_volume", "median")).to_string())
        out["second_divisions"] = E
    json.dump(out, open(os.path.join(OUT, "explore.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
