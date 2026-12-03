"""Lineup, player-value, rest and injury features from the Transfermarkt tables.

Everything is what a person can know 10 minutes before kickoff: today's confirmed starting
eleven and bench, each player's last market value published BEFORE today, who started the
club's previous matches, and injuries that began before today. Injury END dates are never
used (they are only known afterwards).

Writes   $FB_DATA/lineup_features.parquet   one row per match (mid), columns *_h, *_a, *_d
         $FB_DATA/xi_arrays.npz             per match and side, the 11 starters: player index
                                            and a few numbers each (for the neural net)
"""
import bisect
import os
import sys
from collections import deque

import numpy as np
import pandas as pd

from pipeline import DATA, learn_name_map, load_matches

TM_DIV = {"GB1": "E0", "ES1": "SP1", "L1": "D1", "IT1": "I1", "FR1": "F1", "PO1": "P1",
          "NL1": "N1", "BE1": "B1", "TR1": "T1", "SC1": "SC0", "GR1": "G1"}
WINDOW = 8         # league games that define the "regular eleven"
SQUAD_GAMES = 15    # games that define the current squad
POS = {"Goalkeeper": 0, "Defender": 1, "Midfield": 2, "Attack": 3}
NO_VALUE = 100_000.0


def _day(s):
    return (pd.to_datetime(s, errors="coerce") - pd.Timestamp("2000-01-01")).dt.days


class AsOf:
    """value(player, day) = last record strictly before day."""

    def __init__(self, df, key, day, val):
        self.d = {}
        df = df.dropna(subset=[day]).sort_values([key, day])
        for k, g in df.groupby(key, sort=False):
            self.d[k] = (g[day].tolist(), g[val].tolist())

    def get(self, k, day, default=None):
        r = self.d.get(k)
        if r is None:
            return default
        i = bisect.bisect_left(r[0], day) - 1
        return r[1][i] if i >= 0 else default


class Roll:
    """Per player: goals + assists and minutes inside a window that ends the day before a match."""

    def __init__(self, ap):
        self.d = {}
        ap = ap.dropna(subset=["day"]).sort_values(["player_id", "day"])
        ga = (ap["goals"].fillna(0) + ap["assists"].fillna(0)).to_numpy(dtype=float)
        mn = ap["minutes_played"].fillna(0).to_numpy(dtype=float)
        pid, day = ap["player_id"].to_numpy(), ap["day"].to_numpy()
        cut = np.flatnonzero(np.diff(pid)) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(pid)]):
            self.d[pid[a]] = (day[a:b].tolist(), np.r_[0.0, np.cumsum(ga[a:b])], np.r_[0.0, np.cumsum(mn[a:b])])

    def get(self, p, day, window):
        """(goals + assists, minutes) in [day - window, day)."""
        r = self.d.get(p)
        if r is None:
            return 0.0, 0.0
        hi = bisect.bisect_left(r[0], day)
        lo = bisect.bisect_left(r[0], day - window)
        return r[1][hi] - r[1][lo], r[2][hi] - r[2][lo]


def build(verbose=True, v2=False):
    """v2=True adds position-split values, star power and player form (goals, assists, minutes) and
    writes lineup_features_v2.parquet; the registered round used v2=False."""
    tm = os.path.join(DATA, "tm")
    rd = lambda name, cols=None: pd.read_csv(os.path.join(tm, name + ".csv.gz"), usecols=cols, low_memory=False)
    games = rd("games")
    games["day"] = _day(games["date"])
    games = games.dropna(subset=["day", "home_club_id", "away_club_id"])
    lu = rd("game_lineups", ["game_id", "club_id", "player_id", "type", "position"])
    ap = rd("appearances", ["game_id", "player_id", "player_club_id", "minutes_played", "date", "goals", "assists"])
    roll = None
    if v2:
        ap["day"] = _day(ap["date"])
        roll = Roll(ap)
    val = rd("player_valuations", ["player_id", "date", "market_value_in_eur"])
    val["day"] = _day(val["date"])
    pl = rd("players", ["player_id", "date_of_birth", "position"])
    pl["birth"] = _day(pl["date_of_birth"])
    tr = rd("transfers", ["player_id", "transfer_date", "to_club_id"])
    tr["day"] = _day(tr["transfer_date"])
    if verbose:
        print("tm: games %d, lineup rows %d, appearances %d, valuations %d" % (len(games), len(lu), len(ap), len(val)), flush=True)

    value = AsOf(val, "player_id", "day", "market_value_in_eur")
    club_of = AsOf(tr, "player_id", "day", "to_club_id")
    birth = dict(zip(pl["player_id"], pl["birth"]))
    pos_of = {p: POS.get(x, 2) for p, x in zip(pl["player_id"], pl["position"])}
    inj_path = os.path.join(DATA, "gh", "player_injuries.csv")
    inj_from = {}
    if os.path.exists(inj_path):
        inj = pd.read_csv(inj_path, usecols=["player_id", "from_date"])
        inj["day"] = _day(inj["from_date"])
        for p, g in inj.dropna(subset=["day"]).sort_values("day").groupby("player_id"):
            inj_from[p] = g["day"].tolist()
        inj_last_day = int(inj["day"].max())
    else:
        inj_last_day = -1

    lu["start"] = lu["type"].astype(str).str.startswith("starting")
    starters = lu[lu["start"]].groupby(["game_id", "club_id"])["player_id"].agg(list).to_dict()
    bench = lu[~lu["start"]].groupby(["game_id", "club_id"])["player_id"].agg(list).to_dict()
    mins = {}
    for g, c, p, mn in zip(ap["game_id"], ap["player_club_id"], ap["player_id"], ap["minutes_played"]):
        mins.setdefault((g, c), {})[p] = mn
    del lu, ap

    # one row per club and game, in time order per club
    cols = ["game_id", "day", "competition_id", "competition_type"]
    h = games[cols + ["home_club_id", "home_club_manager_name"]].rename(columns={"home_club_id": "club", "home_club_manager_name": "mgr"})
    a = games[cols + ["away_club_id", "away_club_manager_name"]].rename(columns={"away_club_id": "club", "away_club_manager_name": "mgr"})
    cg = pd.concat([h.assign(is_home=1), a.assign(is_home=0)]).sort_values(["club", "day", "game_id"])
    league = cg["competition_type"].astype(str).eq("domestic_league").to_numpy()

    rows, xi_rows = [], {}
    club_arr, game_arr, day_arr, mgr_arr = cg["club"].to_numpy(), cg["game_id"].to_numpy(), cg["day"].to_numpy(), cg["mgr"].to_numpy()
    start = 0
    n = len(cg)
    while start < n:
        end = start
        club = club_arr[start]
        while end < n and club_arr[end] == club:
            end += 1
        win = deque(maxlen=WINDOW)      # league games: (starters, minutes dict)
        recent = deque(maxlen=SQUAD_GAMES)  # any game: (day, set of players in the matchday squad)
        last_seen = {}                  # player -> last day he was in a matchday squad
        prev_xi, prev_day, prev_league, mgr, mgr_games = None, None, True, None, 0
        days_hist = []
        for i in range(start, end):
            g, day = game_arr[i], int(day_arr[i])
            S = starters.get((g, club))
            B = bench.get((g, club), [])
            mgr_games = mgr_games + 1 if mgr_arr[i] == mgr else 0
            mgr = mgr_arr[i]
            r = {"game_id": g, "club": club, "has_xi": float(S is not None and len(S) >= 10),
                 "rest_all": float(min(day - prev_day, 30)) if prev_day is not None else np.nan,
                 "games_21d": float(sum(1 for d in days_hist if day - d <= 21)),
                 "prev_not_league": float(not prev_league), "mgr_games": float(min(mgr_games, 60))}
            if r["has_xi"]:
                Sset, squad_today = set(S), set(S) | set(B)
                v = {p: (value.get(p, day) or NO_VALUE) for p in squad_today}
                # regular eleven: most minutes over the last league games, among players still here
                tot = {}
                for st, mn in win:
                    for p in st:
                        tot[p] = tot.get(p, 0.0) + (mn.get(p) or 60.0)
                    for p, x in mn.items():
                        if p not in st:
                            tot[p] = tot.get(p, 0.0) + (x or 0.0)
                here = {p: t for p, t in tot.items() if p in squad_today or club_of.get(p, day, club) == club}
                reg = sorted(here, key=here.get, reverse=True)[:11]
                denom = max(len(win), 1) * 90.0
                for p in reg:
                    if p not in v:
                        v[p] = value.get(p, day) or NO_VALUE
                xi_val = sum(v[p] for p in S)
                r["xi_val"] = np.log(xi_val)
                r["xi_val_meanlog"] = float(np.mean([np.log(v[p]) for p in S]))
                r["bench_val"] = np.log(sum(v[p] for p in B) + NO_VALUE)
                r["xi_share"] = float(np.mean([tot.get(p, 0.0) / denom for p in S])) if win else np.nan
                if len(win) >= 3 and len(reg) == 11:
                    reg_val = sum(v[p] for p in reg)
                    miss = [p for p in reg if p not in Sset]
                    absent = [p for p in miss if p not in squad_today]
                    r["reg_val"] = np.log(reg_val)
                    r["xi_vs_reg"] = r["xi_val"] - r["reg_val"]
                    r["n_reg_missing"] = float(len(miss))
                    r["n_reg_absent"] = float(len(absent))
                    r["miss_val_share"] = sum(v[p] for p in miss) / reg_val
                    r["absent_val_share"] = sum(v[p] for p in absent) / reg_val
                # the squad: everyone in a matchday squad lately; who of them is out, and injured
                squad = set()
                for d_, s_ in recent:
                    if day - d_ <= 120:
                        squad |= s_
                squad = {p for p in squad if p in squad_today or club_of.get(p, day, club) == club}
                if squad:
                    sv = {p: (v.get(p) or value.get(p, day) or NO_VALUE) for p in squad | squad_today}
                    top = sorted(sv.values(), reverse=True)
                    r["squad18_val"] = np.log(sum(top[:18]))
                    r["best11_val"] = np.log(sum(top[:11]))
                    r["xi_vs_best"] = r["xi_val"] - r["best11_val"]
                    out = [p for p in squad if p not in squad_today]
                    if day <= inj_last_day:
                        hurt = []
                        for p in out:
                            f = inj_from.get(p)
                            if f:
                                j = bisect.bisect_left(f, day) - 1
                                if j >= 0 and f[j] >= last_seen.get(p, -10 ** 9) and day - f[j] <= 365:
                                    hurt.append(p)
                        tot_sv = sum(sv[p] for p in squad)
                        r["inj_n"] = float(len(hurt))
                        r["inj_val_share"] = sum(sv[p] for p in hurt) / tot_sv
                if v2:
                    by_pos = [NO_VALUE / 10] * 4
                    for p in S:
                        by_pos[pos_of.get(p, 2)] += v[p]
                    for name, x in zip(("gk", "def", "mid", "att"), by_pos):
                        r["xi_val_" + name] = np.log(x)
                    r["xi_top3_val"] = np.log(sum(sorted((v[p] for p in S), reverse=True)[:3]))
                    ga, mn365, mn30 = 0.0, 0.0, 0.0
                    for p in S:
                        g_, m_ = roll.get(p, day, 365)
                        ga += g_ / max(m_, 900.0) * 90.0           # per 90, shrunk for players with few minutes
                        mn365 += m_
                        mn30 += roll.get(p, day, 30)[1]
                    r["xi_ga90"], r["xi_min365"], r["xi_min30"] = ga, mn365 / len(S) / 90.0, mn30 / len(S) / 90.0
                    if len(win) >= 3 and len(reg) == 11:
                        miss_ga = 0.0
                        for p in miss:
                            g_, m_ = roll.get(p, day, 365)
                            miss_ga += g_ / max(m_, 900.0) * 90.0
                        r["miss_ga90"] = miss_ga
                ages = [(day - birth[p]) / 365.25 for p in S if birth.get(p) == birth.get(p) and birth.get(p) is not None]
                r["xi_age"] = float(np.mean(ages)) if ages else np.nan
                r["n_changes"] = float(len(Sset - prev_xi)) if prev_xi is not None else np.nan
                xi_rows[(g, club)] = [(p, np.log(v[p]), (day - birth[p]) / 365.25 if birth.get(p) == birth.get(p) and birth.get(p) is not None else 26.0,
                                       tot.get(p, 0.0) / denom if win else 0.5, pos_of.get(p, 2)) for p in S[:11]]
                if league[i]:
                    win.append((Sset, mins.get((g, club), {})))
                recent.append((day, squad_today))
                for p in squad_today:
                    last_seen[p] = day
                prev_xi = Sset
            rows.append(r)
            prev_day, prev_league = day, bool(league[i])
            days_hist.append(day)
            if len(days_hist) > 12:
                days_hist.pop(0)
        start = end
    F = pd.DataFrame(rows)
    if verbose:
        print("club-games %d, with a lineup %.1f%%" % (len(F), 100 * F["has_xi"].mean()), flush=True)

    # ---- attach to the football-data matches
    m = load_matches(verbose=False)
    lg = games[games["competition_id"].isin(TM_DIV)].copy()
    src = pd.DataFrame({"div": lg["competition_id"].map(TM_DIV), "date": pd.to_datetime(lg["date"]),
                        "home": lg["home_club_id"].astype(int).astype(str), "away": lg["away_club_id"].astype(int).astype(str),
                        "hg": lg["home_club_goals"].astype(float), "ag": lg["away_club_goals"].astype(float),
                        "game_id": lg["game_id"], "hc": lg["home_club_id"], "ac": lg["away_club_id"]})
    nm = learn_name_map(src, m)
    src["home_name"], src["away_name"] = src["home"].map(nm), src["away"].map(nm)
    src = src.dropna(subset=["home_name", "away_name"])
    j = m[["mid", "div", "date", "home_name", "away_name"]].merge(src, on=["div", "home_name", "away_name"], suffixes=("", "_tm"))
    j["gap"] = (j["date"] - j["date_tm"]).dt.days.abs()
    j = j[j["gap"] <= 3].sort_values("gap").drop_duplicates("mid").drop_duplicates("game_id")
    if verbose:
        top = m[m["div"].isin(TM_DIV.values()) & (m["season"] >= 2012)]
        print("clubs mapped %d; matches linked %d of %d top-division matches since 2012/13" % (len(nm), j["mid"].isin(top["mid"]).sum(), len(top)), flush=True)
    feat_cols = [c for c in F.columns if c not in ("game_id", "club")]
    Fi = F.set_index(["game_id", "club"])
    out = pd.DataFrame({"mid": j["mid"].to_numpy()})
    for side, col in (("h", "hc"), ("a", "ac")):
        part = Fi.reindex(pd.MultiIndex.from_arrays([j["game_id"], j[col]]))[feat_cols].reset_index(drop=True)
        part.columns = ["lu_%s_%s" % (c, side) for c in feat_cols]
        out = pd.concat([out, part], axis=1)
    for c in ("xi_val", "xi_val_meanlog", "bench_val", "xi_vs_reg", "xi_vs_best", "squad18_val", "miss_val_share",
              "absent_val_share", "n_reg_missing", "rest_all", "xi_share", "inj_val_share",
              "xi_top3_val", "xi_ga90", "xi_min30", "miss_ga90"):
        if "lu_%s_h" % c in out:
            out["lu_%s_d" % c] = out["lu_%s_h" % c] - out["lu_%s_a" % c]
    if v2:
        # attack against the other side's defence and goalkeeper, in value terms
        out["lu_att_vs_def_h"] = out["lu_xi_val_att_h"] - out["lu_xi_val_def_a"]
        out["lu_att_vs_def_a"] = out["lu_xi_val_att_a"] - out["lu_xi_val_def_h"]
        out.to_parquet(os.path.join(DATA, "lineup_features_v2.parquet"), index=False)
        if verbose:
            print("lineup features v2: %d matches, %d columns" % (len(out), out.shape[1] - 1), flush=True)
        return out
    out.to_parquet(os.path.join(DATA, "lineup_features.parquet"), index=False)

    # ---- player arrays for the neural net: index 0 = no player, 1 = rare player
    counts = {}
    for v in xi_rows.values():
        for p, *_ in v:
            counts[p] = counts.get(p, 0) + 1
    index = {p: k + 2 for k, p in enumerate(sorted(p for p, c in counts.items() if c >= 20))}
    ids = np.zeros((len(m), 2, 11), dtype=np.int32)
    num = np.zeros((len(m), 2, 11, 3), dtype=np.float32)
    pos = np.zeros((len(m), 2, 11), dtype=np.int8)
    mid_arr = j["mid"].to_numpy()
    for s, col in enumerate(("hc", "ac")):
        for mid, g, c in zip(mid_arr, j["game_id"].to_numpy(), j[col].to_numpy()):
            v = xi_rows.get((g, c))
            if not v:
                continue
            for k, (p, lv, age, share, ps) in enumerate(v):
                ids[mid, s, k] = index.get(p, 1)
                num[mid, s, k] = ((lv - 14.5) / 1.5, (age - 26.0) / 4.0, share - 0.5)
                pos[mid, s, k] = ps
    np.savez_compressed(os.path.join(DATA, "xi_arrays.npz"), ids=ids, num=num, pos=pos, n_players=len(index) + 2)
    if verbose:
        print("lineup features: %d matches, %d columns; players with an own vector: %d" % (len(out), out.shape[1] - 1, len(index)), flush=True)
    return out


if __name__ == "__main__":
    build(v2="--v2" in sys.argv)
