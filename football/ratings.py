"""Team ratings updated match by match. Every value returned for a match is the rating
BEFORE that match, so nothing here can see the result it is used to predict.

elo_ratings      one number per team, result based, with margin of victory and a home
                 advantage per division that adapts online
poisson_ratings  attack and defence per team for any count (goals, shots, shots on target,
                 xG, corners): an online Dixon-Coles. lam = exp(mu_div + home_div + att - def)
score_probs      turns two expected-goal numbers into win/draw/loss with the Dixon-Coles
                 low-score correction
"""
import math

import numpy as np

TIER_GAP_ELO = 220.0
TIER_GAP_LOG = 0.30


def _newcomer(values, default, drop):
    """Rating for a team never seen before: a bit below the division's middle."""
    if len(values) >= 6:
        v = np.asarray(values)
        return float(np.mean(v) - drop * np.std(v))
    return default


def elo_ratings(m, k=18.0, hfa0=65.0, k_hfa=0.05, regress=0.0, margin=True):
    """Returns dict of arrays aligned with m: elo_h, elo_a, elo_hfa (division home edge used)."""
    n = len(m)
    home, away = m["home"].to_numpy(), m["away"].to_numpy()
    div, season, tier = m["div"].to_numpy(), m["season"].to_numpy(), m["tier"].to_numpy()
    hg, ag, played = m["hg"].to_numpy(), m["ag"].to_numpy(), m["played"].to_numpy()
    R, last_season, hfa, members = {}, {}, {}, {}
    eh, ea, eh_adv = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        d = div[i]
        H = hfa.setdefault(d, hfa0)
        mem = members.setdefault(d, {})
        for t in (home[i], away[i]):
            if t not in R:
                R[t] = _newcomer([R[x] for x in mem if x in R], 1500.0 - TIER_GAP_ELO * (tier[i] - 1), 0.5)
            elif regress and last_season.get(t, season[i]) != season[i] and mem:
                mu = np.mean([R[x] for x in mem if x in R]) if mem else R[t]
                R[t] += regress * (mu - R[t])
            last_season[t] = season[i]
            mem[t] = season[i]
        rh, ra = R[home[i]], R[away[i]]
        eh[i], ea[i], eh_adv[i] = rh, ra, H
        if not played[i]:
            continue
        exp_h = 1.0 / (1.0 + 10 ** (-(rh + H - ra) / 400.0))
        s = 1.0 if hg[i] > ag[i] else (0.5 if hg[i] == ag[i] else 0.0)
        gd = abs(hg[i] - ag[i])
        g = 1.0 if (gd <= 1 or not margin) else (1.5 if gd == 2 else (11.0 + gd) / 8.0)
        delta = k * g * (s - exp_h)
        R[home[i]] = rh + delta
        R[away[i]] = ra - delta
        hfa[d] = H + k_hfa * g * (s - exp_h) * 10.0
        # forget teams that left the division two seasons ago
        if len(mem) > 30:
            for t in [t for t, s_ in mem.items() if s_ < season[i] - 1]:
                del mem[t]
    return {"elo_h": eh, "elo_a": ea, "elo_hfa": eh_adv}


def poisson_ratings(m, xh, xa, k=0.045, k_mu=0.004, k_home=0.004, mu0=None, home0=0.25, regress=0.0):
    """Online attack/defence ratings for the counts xh (home side) and xa (away side).
    NaN counts leave the ratings untouched. Returns pre-match values:
      att_h, def_h, att_a, def_a, lam_h, lam_a
    The step is (count - expected) / expected-level, which is the Poisson gradient scaled so
    that one learning rate works for goals (about 1.4 a game) and shots (about 12)."""
    n = len(m)
    home, away = m["home"].to_numpy(), m["away"].to_numpy()
    div, season, tier = m["div"].to_numpy(), m["season"].to_numpy(), m["tier"].to_numpy()
    xh = np.asarray(xh, dtype=float)
    xa = np.asarray(xa, dtype=float)
    if mu0 is None:
        mu0 = math.log(max(np.nanmean(np.concatenate([xh, xa])), 1e-3)) - home0 / 2
    A, D, MU, HO, members, last_season = {}, {}, {}, {}, {}, {}
    out = {k_: np.zeros(n) for k_ in ("att_h", "def_h", "att_a", "def_a", "lam_h", "lam_a")}
    for i in range(n):
        d = div[i]
        mu = MU.setdefault(d, mu0)
        ho = HO.setdefault(d, home0)
        mem = members.setdefault(d, {})
        for t in (home[i], away[i]):
            if t not in A:
                base = -TIER_GAP_LOG * (tier[i] - 1)
                A[t] = _newcomer([A[x] for x in mem if x in A], base, 0.5)
                D[t] = _newcomer([D[x] for x in mem if x in D], base, 0.5)
            elif regress and last_season.get(t, season[i]) != season[i] and mem:
                A[t] += regress * (np.mean([A[x] for x in mem]) - A[t])
                D[t] += regress * (np.mean([D[x] for x in mem]) - D[t])
            last_season[t] = season[i]
            mem[t] = season[i]
        h, a = home[i], away[i]
        lh = math.exp(mu + ho + A[h] - D[a])
        la = math.exp(mu + A[a] - D[h])
        out["att_h"][i], out["def_h"][i], out["att_a"][i], out["def_a"][i] = A[h], D[h], A[a], D[a]
        out["lam_h"][i], out["lam_a"][i] = lh, la
        if xh[i] != xh[i] or xa[i] != xa[i]:
            continue
        base = math.exp(mu + ho / 2)
        e_h = (xh[i] - lh) / base
        e_a = (xa[i] - la) / base
        A[h] += k * e_h
        D[a] -= k * e_h
        A[a] += k * e_a
        D[h] -= k * e_a
        MU[d] = mu + k_mu * (e_h + e_a)
        HO[d] = ho + k_home * (e_h - e_a)
        if len(mem) > 30:
            for t in [t for t, s_ in mem.items() if s_ < season[i] - 1]:
                del mem[t]
    return out


def score_probs(lam_h, lam_a, rho=0.0, max_goals=10):
    """Win/draw/loss from independent Poisson scores with the Dixon-Coles correction rho
    on 0-0, 1-0, 0-1 and 1-1. Returns array (n, 3) ordered home, draw, away."""
    lh = np.asarray(lam_h, dtype=float)[:, None]
    la = np.asarray(lam_a, dtype=float)[:, None]
    g = np.arange(max_goals + 1)[None, :]
    logfact = np.cumsum(np.log(np.maximum(np.arange(max_goals + 1), 1)))[None, :]
    ph = np.exp(g * np.log(lh) - lh - logfact)
    pa = np.exp(g * np.log(la) - la - logfact)
    M = ph[:, :, None] * pa[:, None, :]
    if rho:
        lh1, la1 = lh[:, 0], la[:, 0]
        M[:, 0, 0] *= 1 - lh1 * la1 * rho
        M[:, 0, 1] *= 1 + lh1 * rho
        M[:, 1, 0] *= 1 + la1 * rho
        M[:, 1, 1] *= 1 - rho
    M = np.maximum(M, 0)
    M /= M.sum((1, 2), keepdims=True)
    i, j = np.indices((max_goals + 1, max_goals + 1))
    return np.stack([(M * (i > j)).sum((1, 2)), (M * (i == j)).sum((1, 2)), (M * (i < j)).sum((1, 2))], 1)
