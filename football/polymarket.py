"""Polymarket match table: one row per match with the price of home / draw / away at fixed
minutes before kickoff, the fee that applied, and the football-data match it belongs to.

Reads   $FB_DATA/pm/events/*.json   (fetch_data.py pm_events)
        $FB_DATA/pm/prices.jsonl    (fetch_data.py pm_prices)
Writes  $FB_DATA/pm_matches.parquet

Kickoff: Polymarket's own game start and football-data's kickoff (UK clock, turned into UTC)
must agree to within 5 minutes, otherwise the match is left out of the profit test. A wrong
kickoff would let a price from inside the match pass as a pre-match price.
"""
import bisect
import json
import os
import re
import sys

import numpy as np
import pandas as pd

import fetch_data as F
from pipeline import DATA, load_matches

PM_DIV = {"epl": "E0", "lal": "SP1", "bun": "D1", "sea": "I1", "fl1": "F1", "por": "P1", "ere": "N1",
          "bel1": "B1", "tur": "T1", "scop": "SC0", "gre1": "G1",
          "elc": "E1", "el1": "E2", "el2": "E3", "enl": "EC", "bl2": "D2", "itsb": "I2", "es2": "SP2", "fr2": "F2"}
MINUTES = (120, 90, 75, 60, 45, 30, 20, 10, 5, 0)          # price read this many minutes before kickoff
SIDES = ("home", "draw", "away")


def _price_at(bars, t, max_age=None):
    """Last bar at or before t. Returns (price, age in seconds) or (nan, nan)."""
    if not bars:
        return np.nan, np.nan
    ts = [b[0] for b in bars]
    i = bisect.bisect_right(ts, t) - 1
    if i < 0:
        return np.nan, np.nan
    age = t - ts[i]
    if max_age is not None and age > max_age:
        return np.nan, age
    return bars[i][1], age


def _market_meta():
    """market id -> fee rate, fee switch, volume, resolved price of YES; event id -> teams in home/away order."""
    d = os.path.join(DATA, "pm", "events")
    mk, evs = {}, {}
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".json"):
            continue
        for ev in json.load(open(os.path.join(d, fn), encoding="utf-8")):
            order = {t.get("ordering"): t.get("name") for t in ev.get("teams") or []}
            evs[ev.get("id")] = {"team_home": order.get("home"), "team_away": order.get("away"),
                                 "event_volume": ev.get("volume"), "neg_risk": bool(ev.get("negRisk"))}
            for m in ev.get("markets") or []:
                fs = m.get("feeSchedule") or {}
                try:
                    yes = float(json.loads(m.get("outcomePrices") or "[]")[0])
                except Exception:
                    yes = np.nan
                mk[m.get("id")] = {"fee_on": bool(m.get("feesEnabled")), "fee_rate": float(fs.get("rate") or 0.0),
                                   "fee_exp": float(fs.get("exponent") or 1.0), "fee_type": m.get("feeType") or "",
                                   "volume": float(m.get("volume") or 0.0), "yes": yes,
                                   "tick": m.get("orderPriceMinTickSize"), "closed": bool(m.get("closed"))}
    return mk, evs


def build_table(verbose=True):
    mk, evs = _market_meta()
    rows = {}
    for line in open(os.path.join(DATA, "pm", "prices.jsonl"), encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:          # a line still being written by a running download
            continue
        e = rows.setdefault(r["event_id"], {
            "event_id": r["event_id"], "sport": r["sport"], "div": PM_DIV.get(r["sport"]), "slug": r["event_slug"],
            "title": r["event_title"], "pm_home": r["home"], "pm_away": r["away"], "kickoff": r["kickoff"],
            "game_start": r["game_start"], "event_start": r["event_start"], "score": r.get("score")})
        s = r["side"][0]
        meta = mk.get(r["market_id"], {})
        fine = r.get("history_fine") or []
        coarse = r.get("history") or []
        bars = sorted(coarse + fine)
        k = r["kickoff"]
        for mnt in MINUTES:
            # 1-minute bars inside the last 2 hours; a bar older than 30 minutes is not a quote
            p, age = _price_at(bars, k - 60 * mnt, max_age=1800)
            e["p%d_%s" % (mnt, s)] = p
            if mnt == 10:
                e["age10_%s" % s] = age
        e["p1440_%s" % s] = _price_at(coarse, k - 86400, max_age=3 * 3600)[0]
        e["n_fine_%s" % s] = len(fine)
        e["mode_fine_%s" % s] = r.get("mode_fine")
        e["yes_%s" % s] = meta.get("yes", np.nan)
        e["vol_%s" % s] = meta.get("volume", np.nan)
        e["fee_on_%s" % s] = meta.get("fee_on", False)
        e["fee_rate_%s" % s] = meta.get("fee_rate", 0.0) if meta.get("fee_on") else 0.0
        e["fee_exp_%s" % s] = meta.get("fee_exp", 1.0)
        e["market_id_%s" % s] = r["market_id"]
        e["token_%s" % s] = r["token_yes"]
    T = pd.DataFrame(list(rows.values()))
    for c in ("team_home", "team_away", "event_volume", "neg_risk"):
        T[c] = T["event_id"].map(lambda i: evs.get(i, {}).get(c))
    T["kick_utc"] = pd.to_datetime(T["kickoff"], unit="s")
    # resolved outcome: 0 home, 1 draw, 2 away, -1 not cleanly resolved
    Y = T[["yes_h", "yes_d", "yes_a"]].to_numpy(dtype=float)
    clean = (np.nan_to_num(Y, nan=-1).max(1) == 1.0) & (np.isclose(np.nansum(Y, 1), 1.0))
    T["pm_y"] = np.where(clean, np.nan_to_num(Y, nan=-1).argmax(1), -1)
    if verbose:
        print("polymarket: %d match events with prices, %d in mapped divisions, %d cleanly resolved" % (
            len(T), T["div"].notna().sum(), (T["pm_y"] >= 0).sum()), flush=True)
    return T


def learn_names(T, m, min_votes=2):
    """Polymarket team name -> football-data name, per division, with no hand-made table.
    A Polymarket match and a football-data match are candidates when division and result agree and
    the dates are at most a day apart. A team's true name is on its side in every one of its
    matches; any other name only by coincidence. So the most frequent name wins, by a clear margin."""
    f = m[m["played"]][["div", "date", "home_name", "away_name", "y"]]
    t = T[(T["pm_y"] >= 0) & T["div"].notna()][["div", "kick_utc", "pm_home", "pm_away", "pm_y"]].copy()
    t["date"] = t["kick_utc"].dt.normalize()
    votes = {}
    for shift in (0, 1, -1):
        a = t.assign(date=t["date"] + pd.Timedelta(days=shift))
        j = a.merge(f, left_on=["div", "date", "pm_y"], right_on=["div", "date", "y"])
        for d, ph, pa, fh, fa in zip(j["div"], j["pm_home"], j["pm_away"], j["home_name"], j["away_name"]):
            w = 1.0 if shift == 0 else 0.5
            votes.setdefault((d, ph), {}).setdefault(fh, 0.0)
            votes[(d, ph)][fh] += w
            votes.setdefault((d, pa), {}).setdefault(fa, 0.0)
            votes[(d, pa)][fa] += w
    out, weak = {}, []
    for k, v in votes.items():
        rank = sorted(v.items(), key=lambda x: -x[1])
        best, second = rank[0], (rank[1] if len(rank) > 1 else (None, 0.0))
        if best[1] >= min_votes and best[1] >= 1.6 * second[1]:
            out[k] = best[0]
        else:
            weak.append((k, rank[:3]))
    return out, weak


def attach(T, m, verbose=True):
    """Add mid (football-data match id) to the Polymarket table."""
    nm, weak = learn_names(T, m)
    T = T.copy()
    T["home_name"] = [nm.get((d, n)) for d, n in zip(T["div"], T["pm_home"])]
    T["away_name"] = [nm.get((d, n)) for d, n in zip(T["div"], T["pm_away"])]
    # football-data kickoff is on the UK clock
    kick = m["kick"].dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC").dt.tz_localize(None)
    f = m[["mid", "div", "season", "home_name", "away_name", "y", "has_time"]].assign(fd_kick_utc=kick, fd_date=m["date"])
    j = T.merge(f, on=["div", "home_name", "away_name"], how="inner")
    j["gap_days"] = (j["kick_utc"].dt.normalize() - j["fd_date"]).dt.days.abs()
    j = j[j["gap_days"] <= 2].sort_values(["gap_days", "event_id"]).drop_duplicates("event_id").drop_duplicates("mid")
    j["how"] = "names"
    # second pass for one-off spellings ("Spurs", "Villa"): same division, same result, a day apart at most,
    # and one side's name clearly the same; the candidate must be the only one that fits
    from difflib import SequenceMatcher
    sim = lambda a, b: 1.0 if (F._norm(a) in F._norm(b) or F._norm(b) in F._norm(a)) else SequenceMatcher(None, F._norm(a), F._norm(b)).ratio()
    left = T[T["div"].notna() & (T["pm_y"] >= 0) & ~T["event_id"].isin(j["event_id"])]
    free = f[~f["mid"].isin(j["mid"]) & (f["y"] >= 0)]
    extra = []
    for _, r in left.iterrows():
        d0 = r["kick_utc"].normalize()
        c = free[(free["div"] == r["div"]) & (free["y"] == r["pm_y"]) & ((free["fd_date"] - d0).dt.days.abs() <= 1)]
        fits = [(max(sim(r["pm_home"], x["home_name"]), 0.0), max(sim(r["pm_away"], x["away_name"]), 0.0), i) for i, x in c.iterrows()]
        fits = [t for t in fits if max(t[0], t[1]) >= 0.7 and min(t[0], t[1]) >= 0.0]
        if len(fits) == 1:
            x = c.loc[fits[0][2]]
            row = dict(r.to_dict(), **x.to_dict())
            row.update(home_name=x["home_name"], away_name=x["away_name"], gap_days=abs((x["fd_date"] - d0).days), how="fallback")
            extra.append(row)
            free = free[free["mid"] != x["mid"]]
    if extra:
        j = pd.concat([j, pd.DataFrame(extra)[j.columns]], ignore_index=True)
    j["kick_gap_min"] = (j["kick_utc"] - j["fd_kick_utc"]).dt.total_seconds() / 60.0
    if verbose:
        inn = T["div"].notna()
        print("names mapped %d (unclear %d); matches linked %d of %d Polymarket events in mapped divisions" % (
            len(nm), len(weak), len(j), inn.sum()), flush=True)
        for k, r in weak[:20]:
            print("   unclear", k, r, flush=True)
        ok = j["pm_y"] >= 0
        print("result agrees with football-data on %d of %d resolved linked matches" % (
            (j["pm_y"][ok] == j["y"][ok]).sum(), ok.sum()), flush=True)
    return j


def main():
    T = build_table()
    m = load_matches(verbose=False)
    j = attach(T, m)
    j.to_parquet(os.path.join(DATA, "pm_matches.parquet"), index=False)
    g = j.groupby(["div", "season"]).size().unstack(fill_value=0)
    print(g.to_string(), flush=True)
    gap = j["kick_gap_min"].abs()
    print("kickoff gap (minutes) between the two sources: within 5: %d, 5-20: %d, 20-90: %d, more: %d, no time: %d" % (
        (gap <= 5).sum(), ((gap > 5) & (gap <= 20)).sum(), ((gap > 20) & (gap <= 90)).sum(), (gap > 90).sum(), gap.isna().sum()), flush=True)
    has = j[["p10_h", "p10_d", "p10_a"]].notna().all(axis=1)
    print("price for all three outcomes 10 minutes before kickoff: %d of %d" % (has.sum(), len(j)), flush=True)
    s = j.loc[has, ["p10_h", "p10_d", "p10_a"]].sum(axis=1)
    print("sum of the three prices at 10 minutes: mean %.4f, 5%% %.4f, 95%% %.4f" % (s.mean(), s.quantile(0.05), s.quantile(0.95)), flush=True)


if __name__ == "__main__":
    main()
