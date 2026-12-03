"""Load football-data.co.uk season files into one table, and turn odds into probabilities.

One row per match. Odds columns are renamed to a fixed scheme:
    pre-match   b365_h/d/a   ps_h/d/a (Pinnacle)   avg_h/d/a   max_h/d/a
    closing     psc_h/d/a    b365c_h/d/a           avgc_h/d/a  maxc_h/d/a
    lines       ah (pre-match Asian handicap of the home side), ahc (closing), ou odds over/under 2.5
"""
import glob
import io
import os
import re

import numpy as np
import pandas as pd

TOP = ["E0", "SP1", "D1", "I1", "F1", "P1", "N1", "B1", "T1", "SC0", "G1"]
LEAGUE_NAMES = {"E0": "England", "SP1": "Spain", "D1": "Germany", "I1": "Italy", "F1": "France",
                "P1": "Portugal", "N1": "Netherlands", "B1": "Belgium", "T1": "Turkey",
                "SC0": "Scotland", "G1": "Greece"}
# second tier below each top division (for promotions), where the files have one
TIER = {"E0": 1, "E1": 2, "E2": 3, "E3": 4, "EC": 5, "SC0": 1, "SC1": 2, "SC2": 3, "SC3": 4,
        "D1": 1, "D2": 2, "I1": 1, "I2": 2, "SP1": 1, "SP2": 2, "F1": 1, "F2": 2,
        "N1": 1, "B1": 1, "P1": 1, "T1": 1, "G1": 1}
COUNTRY = {"E": "ENG", "SC": "SCO", "D": "GER", "I": "ITA", "SP": "ESP", "F": "FRA", "N": "NED",
           "B": "BEL", "P": "POR", "T": "TUR", "G": "GRE"}

STATS = {"FTHG": "hg", "FTAG": "ag", "HTHG": "hthg", "HTAG": "htag", "HS": "hs", "AS": "as_",
         "HST": "hst", "AST": "ast", "HC": "hc", "AC": "ac", "HF": "hf", "AF": "af",
         "HY": "hy", "AY": "ay", "HR": "hr", "AR": "ar"}
ODDS = {
    "b365": ("B365H", "B365D", "B365A"), "ps": ("PSH", "PSD", "PSA"),
    "avg": ("AvgH", "AvgD", "AvgA"), "max": ("MaxH", "MaxD", "MaxA"),
    "psc": ("PSCH", "PSCD", "PSCA"), "b365c": ("B365CH", "B365CD", "B365CA"),
    "avgc": ("AvgCH", "AvgCD", "AvgCA"), "maxc": ("MaxCH", "MaxCD", "MaxCA"),
    "bfe": ("BFEH", "BFED", "BFEA"), "bfec": ("BFECH", "BFECD", "BFECA"),
}
OLD = {"BbAvH": "AvgH", "BbAvD": "AvgD", "BbAvA": "AvgA", "BbMxH": "MaxH", "BbMxD": "MaxD", "BbMxA": "MaxA",
       "BbAv>2.5": "Avg>2.5", "BbAv<2.5": "Avg<2.5", "BbMx>2.5": "Max>2.5", "BbMx<2.5": "Max<2.5",
       "BbAHh": "AHh", "BbAvAHH": "AvgAHH", "BbAvAHA": "AvgAHA", "PH": "PSH", "PD": "PSD", "PA": "PSA"}
EXTRA = {"over": "Avg>2.5", "under": "Avg<2.5", "overc": "AvgC>2.5", "underc": "AvgC<2.5",
         "pover": "P>2.5", "punder": "P<2.5", "poverc": "PC>2.5", "punderc": "PC<2.5",
         "ah": "AHh", "ahc": "AHCh", "ah_h": "AvgAHH", "ah_a": "AvgAHA", "ahc_h": "AvgCAHH", "ahc_a": "AvgCAHA",
         "pah_h": "PAHH", "pah_a": "PAHA", "pahc_h": "PCAHH", "pahc_a": "PCAHA"}


def _read_csv(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    # some old files have rows with more fields than the header: keep the header's width
    head = txt.split("\n", 1)[0]
    n = len(head.rstrip("\r").split(","))
    df = pd.read_csv(io.StringIO(txt), usecols=range(n), engine="python", on_bad_lines="skip")
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]
    return df


def _date(s):
    s = s.astype(str).str.strip()
    out = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    short = pd.to_datetime(s, format="%d/%m/%y", errors="coerce")
    return out.fillna(short)


def load_fd(folder, first_season=2005):
    """Read every <season>_<div>.csv in folder. Season 2425 is stored as season=2024."""
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "*_*.csv"))):
        m = re.match(r"(\d\d)(\d\d)_([A-Z0-9]+)\.csv$", os.path.basename(path))
        if not m:
            continue
        y = int(m.group(1))
        season = 2000 + y if y < 90 else 1900 + y
        if season < first_season:
            continue
        df = _read_csv(path)
        if "HomeTeam" not in df.columns or "FTHG" not in df.columns:
            continue
        df = df.rename(columns={k: v for k, v in OLD.items() if k in df.columns and v not in df.columns})
        df = df[df["HomeTeam"].notna() & df["AwayTeam"].notna()]
        o = pd.DataFrame({"div": m.group(3), "season": season, "date": _date(df["Date"]),
                          "time": df["Time"].astype(str) if "Time" in df.columns else "",
                          "home": df["HomeTeam"].astype(str).str.strip(),
                          "away": df["AwayTeam"].astype(str).str.strip()})
        for src, dst in STATS.items():
            o[dst] = pd.to_numeric(df[src], errors="coerce") if src in df.columns else np.nan
        for name, cols in ODDS.items():
            for c, suf in zip(cols, "hda"):
                o[name + "_" + suf] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
        for dst, src in EXTRA.items():
            o[dst] = pd.to_numeric(df[src], errors="coerce") if src in df.columns else np.nan
        rows.append(o)
    m = pd.concat(rows, ignore_index=True)
    m = m[m["date"].notna()].copy()
    return finish(m)


def finish(m):
    """Common clean-up: kickoff timestamp, result label, ids, sort by time."""
    t = m["time"].astype(str).str.extract(r"(\d{1,2}):(\d\d)")
    hh = pd.to_numeric(t[0], errors="coerce")
    mi = pd.to_numeric(t[1], errors="coerce")
    m["has_time"] = hh.notna()
    m["kick"] = m["date"] + pd.to_timedelta(hh.fillna(15), unit="h") + pd.to_timedelta(mi.fillna(0), unit="m")
    m["played"] = m["hg"].notna() & m["ag"].notna()
    m["y"] = np.where(~m["played"], -1, np.where(m["hg"] > m["ag"], 0, np.where(m["hg"] == m["ag"], 1, 2)))
    m["tier"] = m["div"].map(TIER).fillna(1).astype(int)
    m["country"] = m["div"].str.replace(r"\d+$|C$", "", regex=True).map(COUNTRY).fillna(m["div"])
    m = m.drop_duplicates(["div", "date", "home", "away"])
    m = m.sort_values(["kick", "div", "home"]).reset_index(drop=True)
    m["mid"] = np.arange(len(m))
    return m


def load_gh_mirror(path, first_season=2005):
    """Stand-in used before the original files arrived: the GitHub mirror of the same data
    (Bet365 pre-match and best odds only, no closing odds)."""
    g = pd.read_csv(path, low_memory=False)
    g = g[g["Division"].isin(TIER)]
    d = pd.to_datetime(g["MatchDate"])
    m = pd.DataFrame({"div": g["Division"], "date": d, "time": g["MatchTime"].astype(str),
                      "home": g["HomeTeam"], "away": g["AwayTeam"]})
    m["season"] = np.where(d.dt.month >= 7, d.dt.year, d.dt.year - 1)
    ren = {"FTHome": "hg", "FTAway": "ag", "HTHome": "hthg", "HTAway": "htag", "HomeShots": "hs",
           "AwayShots": "as_", "HomeTarget": "hst", "AwayTarget": "ast", "HomeCorners": "hc",
           "AwayCorners": "ac", "HomeFouls": "hf", "AwayFouls": "af", "HomeYellow": "hy",
           "AwayYellow": "ay", "HomeRed": "hr", "AwayRed": "ar", "OddHome": "b365_h", "OddDraw": "b365_d",
           "OddAway": "b365_a", "MaxHome": "max_h", "MaxDraw": "max_d", "MaxAway": "max_a",
           "Over25": "over", "Under25": "under", "HandiSize": "ah"}
    for k, v in ren.items():
        m[v] = pd.to_numeric(g[k], errors="coerce")
    for name in ODDS:
        for suf in "hda":
            if name + "_" + suf not in m:
                m[name + "_" + suf] = np.nan
    for k in EXTRA:
        if k not in m:
            m[k] = np.nan
    m = m[m["season"] >= first_season]
    return finish(m)


# ----------------------------------------------------------------------------- odds to probabilities
def devig(odds, method="prop"):
    """odds: array (n, k) of decimal odds. Returns probabilities that sum to one.
    prop  : divide by the sum
    power : p_i = q_i ** k with k chosen so they sum to one (shrinks longshots more)
    shin  : Shin's model of a bookmaker facing some informed bettors"""
    o = np.asarray(odds, dtype=float)
    q = 1.0 / o
    s = q.sum(1, keepdims=True)
    if method == "prop":
        return q / s
    if method == "power":
        lo = np.full(len(q), 0.5)
        hi = np.full(len(q), 3.0)
        for _ in range(60):
            k = (lo + hi) / 2
            tot = (q ** k[:, None]).sum(1)
            hi = np.where(tot < 1, k, hi)
            lo = np.where(tot >= 1, k, lo)
        p = q ** ((lo + hi) / 2)[:, None]
        return p / p.sum(1, keepdims=True)
    if method == "shin":
        lo = np.zeros(len(q))
        hi = np.full(len(q), 0.4)
        for _ in range(60):
            z = ((lo + hi) / 2)[:, None]
            p = (np.sqrt(z ** 2 + 4 * (1 - z) * q ** 2 / s) - z) / (2 * (1 - z))
            tot = p.sum(1)
            lo = np.where(tot > 1, z[:, 0], lo)
            hi = np.where(tot <= 1, z[:, 0], hi)
        z = ((lo + hi) / 2)[:, None]
        p = (np.sqrt(z ** 2 + 4 * (1 - z) * q ** 2 / s) - z) / (2 * (1 - z))
        return p / p.sum(1, keepdims=True)
    raise ValueError(method)


def odds_cols(name):
    return [name + "_h", name + "_d", name + "_a"]


def market_probs(m, order=("psc", "avgc", "b365c"), method="prop"):
    """De-vigged probabilities from the first odds source in `order` that the row has.
    Returns (p (n,3) with NaN where no source), source name per row."""
    p = np.full((len(m), 3), np.nan)
    src = np.array([""] * len(m), dtype=object)
    for name in order:
        o = m[odds_cols(name)].to_numpy(dtype=float)
        ok = np.isnan(p[:, 0]) & np.isfinite(o).all(1) & (o > 1.0).all(1)
        if ok.any():
            p[ok] = devig(o[ok], method)
            src[ok] = name
    return p, src
