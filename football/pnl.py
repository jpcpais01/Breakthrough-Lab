"""Profit and loss of the fixed betting rule in PREREG.md.

Polymarket: entry = price 10 minutes before kickoff + spread (1 cent; 0 and 2 as sensitivity)
            + taker fee per share = rate * p * (1 - p) at the fill price. The rate is the one
            Polymarket stores on each market ("as it was"), and 0.05 on every bet ("today's fee").
Rule:       buy an outcome when signal probability - entry cost > threshold (0.02, 0.05). $1 a bet.
Signals:    pure model, market-plus-model stack, closing odds alone, and (not registered, added
            because closing odds are 10 minutes newer than the entry price) the bookmakers'
            earlier pre-match average, which cannot see anything the entry price could not.
The same rule is run at bookmaker closing prices (Pinnacle, best price) on every test match.
Intervals: bootstrap over matches (the bets of one match move together), 95%.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import data
import evaluate as ev
from blend import market_by_source
from pipeline import DATA, OUT, Setup

THRESHOLDS = (0.02, 0.05)
FEE_TODAY = 0.05


def run_rule(P, price, y, thr, spread=0.01, fee=None, kelly=False, groups=None, n_boot=4000, seed=0):
    """P, price: (n,3). fee: (n,3) rate or None. Returns a dict of the bets' summary."""
    ex = price + spread
    f = 0.0 if fee is None else fee * ex * (1.0 - ex)
    cost = ex + f
    ok = np.isfinite(P) & np.isfinite(cost) & (cost > 0.0) & (cost < 1.0)
    take = ok & ((P - cost) > thr)
    i, k = np.where(take)
    if len(i) == 0:
        return {"bets": 0}
    c = cost[i, k]
    win = (y[i] == k)
    stake = 0.25 * (P[i, k] - c) / (1.0 - c) if kelly else np.ones(len(i))
    profit = stake * np.where(win, 1.0 / c - 1.0, -1.0)
    g = i if groups is None else groups[i]
    u, inv = np.unique(g, return_inverse=True)
    gp = np.bincount(inv, weights=profit, minlength=len(u))
    gs = np.bincount(inv, weights=stake, minlength=len(u))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), (n_boot, len(u)))
    roi = gp[idx].sum(1) / gs[idx].sum(1)
    return {"bets": int(len(i)), "matches": int(len(u)), "win_rate": float(win.mean()), "avg_cost": float(c.mean()),
            "avg_edge_claimed": float((P[i, k] - c).mean()), "staked": float(stake.sum()), "profit": float(profit.sum()),
            "roi": float(profit.sum() / stake.sum()), "roi_lo": float(np.quantile(roi, 0.025)),
            "roi_hi": float(np.quantile(roi, 0.975)),
            "by_side": {s: int((k == j).sum()) for j, s in enumerate("hda")}}


def fmt(r):
    if not r.get("bets"):
        return "no bets"
    flag = "" if r["bets"] >= 300 else "  (under 300 bets: not enough to say)"
    return "bets %5d  win %.3f  cost %.3f  ROI %+6.1f%% [%+6.1f%%, %+6.1f%%]%s" % (
        r["bets"], r["win_rate"], r["avg_cost"], 100 * r["roi"], 100 * r["roi_lo"], 100 * r["roi_hi"], flag)


def main():
    S = Setup(verbose=False)
    y, season = S.y, S.season
    z = np.load(os.path.join(OUT, "preds_blend.npz"))
    choice = json.load(open(os.path.join(OUT, "blend_choice.json")))
    by, src = market_by_source(S, choice["devig"])
    signals = {"pure_model": z["pure"], "stack_market_model": z["stack"], "closing_odds": z["market"],
               "prematch_avg_odds": by["avg"], "betfair_exch_close": by["bfec"], "pinnacle_close": by["psc"]}
    out = {"polymarket": {}, "bookmaker": {}, "sharpness": {}}

    # ------------------------------------------------------------------ Polymarket
    pm = pd.read_parquet(os.path.join(DATA, "pm_matches.parquet"))
    pm = pm[pm["div"].isin(data.TOP)]
    mid = pm["mid"].to_numpy()
    price = pm[["p10_h", "p10_d", "p10_a"]].to_numpy(dtype=float)
    fee_was = pm[["fee_rate_h", "fee_rate_d", "fee_rate_a"]].to_numpy(dtype=float)
    fee_now = np.full_like(fee_was, FEE_TODAY)
    yy = y[mid]
    clean = (np.isfinite(price).all(1) & (pm["kick_gap_min"].abs() <= 5).to_numpy() & (yy >= 0)
             & (pm["pm_y"].to_numpy() == yy) & np.isin(season[mid], ev.TEST))
    print("Polymarket matches linked %d; with all three prices at 10 minutes, kickoff confirmed and result agreeing: %d" % (
        len(pm), clean.sum()), flush=True)
    c = pm[clean]
    print(c.groupby(["div", "season"]).size().unstack(fill_value=0).to_string(), flush=True)
    out["polymarket"]["n_matches"] = int(clean.sum())

    # how sharp is the Polymarket price? (same matches, three prices scaled to sum to one)
    pmp = price / price.sum(1, keepdims=True)
    rows = clean.copy()
    ref = {"polymarket_10min": pmp}
    for name, P in signals.items():
        ref[name] = P[mid]
    both = rows & np.all([np.isfinite(v).all(1) for k, v in ref.items() if k in ("polymarket_10min", "closing_odds", "pure_model")], 0)
    print("\nlog loss on the same %d matches" % both.sum(), flush=True)
    for name, P in ref.items():
        k = both & np.isfinite(P).all(1)
        ll = float(ev.logloss_each(P[k], yy[k]).mean())
        d = ev.boot_diff(P[k], pmp[k], yy[k])
        out["sharpness"][name] = {"n": int(k.sum()), "logloss": ll, "vs_polymarket": d}
        print("  %-22s n=%5d  %.4f   vs Polymarket %+.4f [%+.4f, %+.4f]" % (name, k.sum(), ll, d["diff"], d["lo"], d["hi"]), flush=True)
    for mnt in (60, 30, 5, 0):
        pr = pm[["p%d_h" % mnt, "p%d_d" % mnt, "p%d_a" % mnt]].to_numpy(dtype=float)
        k = both & np.isfinite(pr).all(1)
        q = pr / pr.sum(1, keepdims=True)
        print("  polymarket %2d min      n=%5d  %.4f   (10 min on the same rows %.4f)" % (
            mnt, k.sum(), ev.logloss_each(q[k], yy[k]).mean(), ev.logloss_each(pmp[k], yy[k]).mean()), flush=True)

    for fee_name, fee in (("fee_as_it_was", fee_was), ("fee_today", fee_now)):
        for spread in (0.01, 0.0, 0.02):
            for thr in THRESHOLDS:
                for name, P in signals.items():
                    r = run_rule(P[mid][clean], price[clean], yy[clean], thr, spread, fee[clean])
                    out["polymarket"]["%s|spread%.2f|thr%.2f|%s" % (fee_name, spread, thr, name)] = r
    print("\nPolymarket, $1 a bet, spread 1 cent", flush=True)
    for fee_name in ("fee_as_it_was", "fee_today"):
        for thr in THRESHOLDS:
            for name in signals:
                print("  %-14s thr %.2f %-20s %s" % (fee_name, thr, name, fmt(out["polymarket"]["%s|spread0.01|thr%.2f|%s" % (fee_name, thr, name)])), flush=True)
    print("\nsensitivity to the spread (fee as it was, threshold 0.02)", flush=True)
    for spread in (0.0, 0.01, 0.02):
        for name in signals:
            print("  spread %.2f %-20s %s" % (spread, name, fmt(out["polymarket"]["fee_as_it_was|spread%.2f|thr0.02|%s" % (spread, name)])), flush=True)
    print("\nquarter-Kelly stakes (spread 1 cent, fee as it was, threshold 0.02)", flush=True)
    for name, P in signals.items():
        r = run_rule(P[mid][clean], price[clean], yy[clean], 0.02, 0.01, fee_was[clean], kelly=True)
        out["polymarket"]["kelly|%s" % name] = r
        print("  %-20s %s" % (name, fmt(r)), flush=True)
    # not registered: what if trading cost nothing? (João asked on 2026-12-04 whether costs were the problem)
    print("\nno spread and no fee at all (not registered)", flush=True)
    for thr in THRESHOLDS:
        for name, P in signals.items():
            r = run_rule(P[mid][clean], price[clean], yy[clean], thr, 0.0, None)
            out["polymarket"]["no_cost|thr%.2f|%s" % (thr, name)] = r
            print("  thr %.2f %-20s %s" % (thr, name, fmt(r)), flush=True)
    fee_share = (fee_was[clean] > 0).any(1).mean()
    print("\nshare of these matches that carried a taker fee: %.2f" % fee_share, flush=True)

    # ------------------------------------------------------------------ bookmaker closing prices, all test matches
    test = S.scope & np.isin(season, ev.TEST)
    m = S.m
    print("\nsame rule at bookmaker closing prices, every test match (no spread, the margin is in the price)", flush=True)
    for book in ("psc", "maxc", "avgc", "bfec"):
        o = m[data.odds_cols(book)].to_numpy(dtype=float)
        pr = np.where(np.isfinite(o) & (o > 1.0), 1.0 / o, np.nan)
        fee = np.zeros_like(pr)
        for thr in THRESHOLDS:
            for name in ("pure_model", "stack_market_model"):
                r = run_rule(signals[name][test], pr[test], y[test], thr, 0.0, fee[test])
                out["bookmaker"]["%s|thr%.2f|%s" % (book, thr, name)] = r
                print("  %-5s thr %.2f %-20s %s" % (book, thr, name, fmt(r)), flush=True)
    json.dump(out, open(os.path.join(OUT, "pnl.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
