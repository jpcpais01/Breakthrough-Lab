"""Shared set-up for every round: load matches, attach xG, build features, define the scope.

Data folder (not in git, see README): $FB_DATA or /home/claude/fbdata
    fd/   football-data.co.uk season files        us/  Understat JSON
    tm/   transfermarkt-datasets tables           pm/  Polymarket events and prices
    gh/   files fetched straight from GitHub (mirror of results, injuries)
"""
import json
import os

import numpy as np
import pandas as pd

import data
import evaluate as ev
import features

DATA = os.environ.get("FB_DATA", "/home/claude/fbdata")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
US_DIV = {"EPL": "E0", "La_liga": "SP1", "Bundesliga": "D1", "Serie_A": "I1", "Ligue_1": "F1"}


def learn_name_map(src, fd, min_votes=3):
    """Map team names of another source onto football-data names without a hand-made table.
    Two matches are the same match when division, date (within a day) and the score agree and
    that is unique on both sides; each such pair votes for home->home and away->away."""
    f = fd[fd["played"]][["div", "date", "home_name", "away_name", "hg", "ag"]].copy()
    votes = {}
    s = src.dropna(subset=["hg", "ag"]).copy()
    for shift in (0, 1, -1):
        a = s.assign(date=s["date"] + pd.Timedelta(days=shift))
        j = a.merge(f, on=["div", "date", "hg", "ag"], suffixes=("_s", ""))
        j = j[~j.duplicated(["div", "date", "hg", "ag"], keep=False)]
        for hs, hf, as_, af in zip(j["home"], j["home_name"], j["away"], j["away_name"]):
            votes.setdefault(hs, {})
            votes[hs][hf] = votes[hs].get(hf, 0) + 1
            votes.setdefault(as_, {})
            votes[as_][af] = votes[as_].get(af, 0) + 1
    out = {}
    for k, v in votes.items():
        best = max(v, key=v.get)
        if v[best] >= min_votes and v[best] >= 0.6 * sum(v.values()):
            out[k] = best
    return out


def load_understat(folder):
    rows = []
    if not os.path.isdir(folder):
        return pd.DataFrame()
    for fn in sorted(os.listdir(folder)):
        lg, yr = fn.rsplit(".", 1)[0].rsplit("_", 1)
        if lg not in US_DIV:
            continue
        for d in json.load(open(os.path.join(folder, fn), encoding="utf-8"))["dates"]:
            if not d.get("isResult"):
                continue
            rows.append({"div": US_DIV[lg], "season": int(yr), "date": pd.Timestamp(d["datetime"][:10]),
                         "home": d["h"]["title"], "away": d["a"]["title"],
                         "hg": float(d["goals"]["h"]), "ag": float(d["goals"]["a"]),
                         "xg_h": float(d["xG"]["h"]), "xg_a": float(d["xG"]["a"])})
    return pd.DataFrame(rows)


def load_matches(verbose=True):
    fd_dir = os.path.join(DATA, "fd")
    if os.path.isdir(fd_dir) and len(os.listdir(fd_dir)) > 50:
        m = data.load_fd(fd_dir)
        src = "football-data.co.uk originals"
    else:
        m = data.load_gh_mirror(os.path.join(DATA, "gh", "Matches.csv"))
        src = "GitHub mirror (no closing odds)"
    m["home_name"], m["away_name"] = m["home"], m["away"]
    m["home"] = m["country"] + ":" + m["home"]
    m["away"] = m["country"] + ":" + m["away"]
    m["xg_h"], m["xg_a"] = np.nan, np.nan
    us = load_understat(os.path.join(DATA, "us"))
    if len(us):
        nm = learn_name_map(us, m)
        us["home_name"], us["away_name"] = us["home"].map(nm), us["away"].map(nm)
        us = us.dropna(subset=["home_name", "away_name"]).drop_duplicates(["div", "season", "home_name", "away_name"])
        m = m.drop(columns=["xg_h", "xg_a"]).merge(
            us[["div", "season", "home_name", "away_name", "xg_h", "xg_a"]],
            on=["div", "season", "home_name", "away_name"], how="left")
        m = m.sort_values("mid").reset_index(drop=True)
    if verbose:
        top = m[m["div"].isin(data.TOP)]
        print("matches: %d from %s; top divisions %d; xG on %d; closing odds on %d" % (
            len(m), src, len(top), m["xg_h"].notna().sum(), top["psc_h"].notna().sum() + 0), flush=True)
    return m


class Setup:
    """Everything a round needs, built once."""

    def __init__(self, params=None, verbose=True):
        self.m = load_matches(verbose)
        m = self.m
        self.X = features.build(m, params)
        self.y = m["y"].to_numpy()
        self.season = m["season"].to_numpy()
        self.top = m["div"].isin(data.TOP).to_numpy()
        has_close = m[["psc_h", "avgc_h", "b365c_h"]].notna().any(axis=1).to_numpy()
        self.close_order = ("psc", "avgc", "b365c") if has_close.any() else ("b365",)
        self.market = {meth: data.market_probs(m, self.close_order, meth)[0] for meth in ("prop", "power", "shin")}
        self.scope = self.top & (self.y >= 0) & np.isfinite(self.market["prop"]).all(1)
        self.played = self.y >= 0

    def best_market(self):
        """The de-vig method that scores best on the test seasons (PREREG: the market gets the benefit)."""
        k = self.scope & np.isin(self.season, ev.TEST)
        ll = {meth: ev.logloss_each(p[k], self.y[k]).mean() for meth, p in self.market.items()}
        best = min(ll, key=ll.get)
        return best, self.market[best], ll
