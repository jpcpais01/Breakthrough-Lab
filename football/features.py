"""Pre-kickoff features for every match. Everything is built from matches that kicked off
earlier (ratings are read before their update, rolling means are shifted by one match).

build(m) -> DataFrame aligned with m. Columns ending _h belong to the home side, _a to the
away side. No odds in here: market columns are added separately so that "pure" models can
be kept apart from "market plus model" ones.
"""
import numpy as np
import pandas as pd

from ratings import elo_ratings, poisson_ratings, score_probs

# count name -> (home column, away column) in the match table
COUNTS = {"g": ("hg", "ag"), "st": ("hst", "ast"), "s": ("hs", "as_"), "c": ("hc", "ac"), "xg": ("xg_h", "xg_a")}
PARAMS = {"elo_k": 18.0, "pois_k": 0.045, "rho": -0.06}


def _long(m):
    """Two rows per match, one per team, in kickoff order."""
    def side(me, opp, home_flag):
        d = {"mid": m["mid"].to_numpy(), "kick": m["kick"].to_numpy(), "season": m["season"].to_numpy(),
             "div": m["div"].to_numpy(), "team": m["home" if home_flag else "away"].to_numpy(),
             "is_home": home_flag}
        for name, (hc, ac) in COUNTS.items():
            f, a = (hc, ac) if home_flag else (ac, hc)
            d[name + "f"] = m[f].to_numpy(dtype=float) if f in m else np.nan
            d[name + "a"] = m[a].to_numpy(dtype=float) if a in m else np.nan
        d["red"] = m["hr" if home_flag else "ar"].to_numpy(dtype=float)
        return pd.DataFrame(d)
    L = pd.concat([side("h", "a", 1), side("a", "h", 0)], ignore_index=True)
    L["pts"] = np.where(L["gf"].isna(), np.nan, np.where(L["gf"] > L["ga"], 3.0, np.where(L["gf"] == L["ga"], 1.0, 0.0)))
    L["gd"] = L["gf"] - L["ga"]
    return L.sort_values(["kick", "mid"], kind="stable").reset_index(drop=True)


def _ewm(L, col, hl, by="team"):
    return L.groupby(by, sort=False)[col].transform(lambda s: s.shift(1).ewm(halflife=hl, ignore_na=True).mean())


def build(m, params=None):
    P = dict(PARAMS, **(params or {}))
    m = m.copy()
    for c in ("xg_h", "xg_a"):
        if c not in m:
            m[c] = np.nan
    X = pd.DataFrame(index=m.index)
    X["mid"] = m["mid"]
    X["div_code"] = m["div"].astype("category").cat.codes
    X["tier"] = m["tier"]
    X["month"] = m["kick"].dt.month
    X["dow"] = m["kick"].dt.dayofweek

    # ---- ratings
    e = elo_ratings(m, k=P["elo_k"])
    X["elo_h"], X["elo_a"] = e["elo_h"], e["elo_a"]
    X["elo_diff"] = e["elo_h"] + e["elo_hfa"] - e["elo_a"]
    X["elo_hfa"] = e["elo_hfa"]
    for name, (hc, ac) in COUNTS.items():
        r = poisson_ratings(m, m[hc], m[ac], k=P["pois_k"])
        has = m[hc].notna().groupby(m["div"]).transform("mean") > 0.3  # the division records this count
        for k_, v in r.items():
            X["%s_%s" % (name, k_)] = np.where(has, v, np.nan)
        X[name + "_lam_diff"] = X[name + "_lam_h"] - X[name + "_lam_a"]
        X[name + "_sup_h"] = X[name + "_att_h"] - X[name + "_def_a"]
        X[name + "_sup_a"] = X[name + "_att_a"] - X[name + "_def_h"]
    dc = score_probs(X["g_lam_h"].to_numpy(), X["g_lam_a"].to_numpy(), rho=P["rho"])
    X["dc_ph"], X["dc_pd"], X["dc_pa"] = dc[:, 0], dc[:, 1], dc[:, 2]

    # ---- rolling form per team
    L = _long(m)
    L["exp_gd"] = np.nan
    lam = pd.DataFrame({"mid": m["mid"].to_numpy(), "d": (X["g_lam_h"] - X["g_lam_a"]).to_numpy()}).set_index("mid")["d"]
    L["exp_gd"] = np.where(L["is_home"] == 1, 1.0, -1.0) * L["mid"].map(lam).to_numpy()
    L["surprise"] = L["gd"] - L["exp_gd"]          # result against what the ratings expected
    feats = {}
    for hl in (3, 10):
        for col in ("gf", "ga", "stf", "sta", "sf", "sa", "xgf", "xga", "pts", "surprise"):
            feats["%s_e%d" % (col, hl)] = _ewm(L, col, hl)
    L["key_venue"] = L["team"].astype(str) + "|" + L["is_home"].astype(str)
    for col in ("pts", "gd"):
        feats[col + "_venue"] = _ewm(L, col, 6, by="key_venue")
    g = L.groupby("team", sort=False)
    feats["rest"] = (L["kick"] - g["kick"].shift(1)).dt.total_seconds() / 86400.0
    feats["red_last"] = g["red"].shift(1)
    feats["n_season"] = L.groupby(["team", "season"], sort=False).cumcount()
    prev_div = g["div"].shift(1)
    first_of_season = feats["n_season"] == 0
    changed = (prev_div != L["div"]) & prev_div.notna()
    L["moved"] = np.where(first_of_season, changed.astype(float), np.nan)
    L["moved"] = L.groupby(["team", "season"], sort=False)["moved"].ffill()
    feats["new_in_div"] = L["moved"]
    feats["debut"] = g.cumcount() < 10                      # hardly any history for this team
    F = pd.DataFrame(feats)
    F["mid"], F["is_home"] = L["mid"], L["is_home"]
    F["rest"] = F["rest"].clip(upper=30)
    for flag, suf in ((1, "_h"), (0, "_a")):
        part = F[F["is_home"] == flag].drop(columns="is_home").set_index("mid")
        part.columns = [c + suf for c in part.columns]
        X = X.join(part, on="mid")
    for col in ("pts_e3", "pts_e10", "surprise_e3", "surprise_e10", "rest", "stf_e10", "xgf_e10"):
        X[col + "_d"] = X[col + "_h"] - X[col + "_a"]
    X["debut_h"] = X["debut_h"].astype(float)
    X["debut_a"] = X["debut_a"].astype(float)

    # ---- division context: what the last 300 matches of this division looked like
    y = m["y"].to_numpy()
    ctx = pd.DataFrame({"div": m["div"].to_numpy(), "home_win": np.where(y < 0, np.nan, y == 0),
                        "draw": np.where(y < 0, np.nan, y == 1), "goals": (m["hg"] + m["ag"]).to_numpy()},
                       index=m.index)
    for col in ("home_win", "draw", "goals"):
        X["div_" + col] = ctx.groupby("div", sort=False)[col].transform(
            lambda s: s.shift(1).rolling(300, min_periods=50).mean())
    return X


def pure_columns(X):
    return [c for c in X.columns if c != "mid"]
