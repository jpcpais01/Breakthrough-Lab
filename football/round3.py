"""Round 3: neural nets.

  r3_nn_tab    a plain network on the same table the boosting model sees
  r3_nn_full   the table, plus two things learned end to end:
                 team profile   each side's last 10 matches read in order by a small recurrent net
                 player profile today's 11 starters, each a learned vector plus market value, age,
                                position and recent minutes, pooled into one vector per side
               (the same two encoders serve the home and the away side)

The number of epochs is picked on the validation season; every test season is then predicted by
nets refitted on all earlier seasons for that many epochs, three seeds averaged.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import evaluate as ev
import features
from pipeline import DATA, OUT, Setup

K = 10
torch.set_num_threads(4)
NN_FOLDS = ("stack2021", "stack2022", "valid", "test2024", "test2025", "test2026")


def build_sequences(S):
    """seq[mid, side, K, F]: the K matches each side played before this one (zeros where fewer)."""
    m, X = S.m, S.X
    n = len(m)
    parts, mats = [], []
    for flag, me, opp in ((0, "h", "a"), (1, "a", "h")):
        g = lambda c: m[c].to_numpy(dtype=float)
        gf, ga = (g("hg"), g("ag")) if flag == 0 else (g("ag"), g("hg"))
        sf, sa = (g("hs"), g("as_")) if flag == 0 else (g("as_"), g("hs"))
        tf, ta = (g("hst"), g("ast")) if flag == 0 else (g("ast"), g("hst"))
        xf, xa = (g("xg_h"), g("xg_a")) if flag == 0 else (g("xg_a"), g("xg_h"))
        pts = np.where(gf > ga, 1.0, np.where(gf == ga, 0.5, 0.0))
        z = lambda v: (np.asarray(v, dtype=float) - 1500.0) / 200.0
        f = np.stack([gf / 3, ga / 3, np.nan_to_num(sf) / 15, np.nan_to_num(sa) / 15, np.nan_to_num(tf) / 6,
                      np.nan_to_num(ta) / 6, np.nan_to_num(xf) / 3, np.nan_to_num(xa) / 3,
                      np.isfinite(sf).astype(float), np.isfinite(xf).astype(float),
                      np.full(n, 1.0 - flag), z(X["elo_" + me]), z(X["elo_" + opp]), pts], 1)
        parts.append(pd.DataFrame({"mid": m["mid"].to_numpy(), "side": flag, "team": m["home" if flag == 0 else "away"].to_numpy(),
                                   "kick": m["kick"].to_numpy(), "ok": S.played}))
        mats.append(f)
    L = pd.concat(parts, ignore_index=True)
    L["row"] = np.arange(len(L))
    L = L.sort_values(["team", "kick", "mid"], kind="stable").reset_index(drop=True)
    Fm = np.concatenate(mats).astype(np.float32)[L["row"].to_numpy()]
    Fm[~L["ok"].to_numpy()] = 0.0
    pos = L.groupby("team", sort=False).cumcount().to_numpy()
    kick = L["kick"].to_numpy().astype("datetime64[s]").astype(np.int64) / 86400.0
    nF = Fm.shape[1] + 1
    seq = np.zeros((n, 2, K, nF), dtype=np.float32)
    rows = np.arange(len(L))
    mid, side = L["mid"].to_numpy(), L["side"].to_numpy()
    for o in range(1, K + 1):
        ok = pos >= o
        src = rows[ok] - o
        seq[mid[ok], side[ok], K - o, :-1] = Fm[src]
        seq[mid[ok], side[ok], K - o, -1] = np.log1p(np.clip(kick[rows[ok]] - kick[src], 0, 400)) / 6.0
    return seq


class Net(nn.Module):
    def __init__(self, n_tab, n_div, seq_f=0, n_players=0, hidden=128, drop=0.3, use_ids=True, id_drop=0.15):
        super().__init__()
        self.use_seq, self.use_xi = seq_f > 0, n_players > 0
        self.use_ids, self.id_drop = use_ids, id_drop
        self.div = nn.Embedding(n_div, 4)
        width = n_tab + 4
        if self.use_seq:
            self.gru = nn.GRU(seq_f, 32, batch_first=True)
            width += 64
        if self.use_xi:
            self.pemb = nn.Embedding(n_players, 8, padding_idx=0)
            self.ppos = nn.Embedding(4, 3)
            self.phi = nn.Sequential(nn.Linear(14, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU())
            self.rho = nn.Sequential(nn.Linear(32, 32), nn.ReLU())
            width += 66
        self.head = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(drop / 2),
                                  nn.Linear(hidden // 2, 3))

    def forward(self, tab, div, seq=None, ids=None, num=None, pos=None):
        parts = [tab, self.div(div)]
        if self.use_seq:
            b = seq.shape[0]
            _, h = self.gru(seq.reshape(b * 2, K, -1))
            parts.append(h[0].reshape(b, 64))
        if self.use_xi:
            if not self.use_ids:    # anonymous players: only value, age, minutes and position count
                ids = (ids > 0).long()
            elif self.training:     # make the net cope with players it has never seen
                ids = torch.where((torch.rand_like(ids, dtype=torch.float) < self.id_drop) & (ids > 0), torch.ones_like(ids), ids)
            x = torch.cat([self.pemb(ids), self.ppos(pos), num], -1)
            mask = (ids > 0).float().unsqueeze(-1)
            pooled = (self.phi(x) * mask).sum(2) / mask.sum(2).clamp(min=1.0)
            has = (mask.sum(2) > 0).float()
            parts += [(self.rho(pooled) * has).reshape(tab.shape[0], 64), has.reshape(tab.shape[0], 2)]
        return self.head(torch.cat(parts, 1))


class Scaler:
    """Standardise on the training rows; missing values become 0 plus a 'was missing' flag."""

    def __init__(self, A):
        self.mu, self.sd = np.nanmean(A, 0), np.nanstd(A, 0) + 1e-6
        self.flag = np.where(np.isnan(A).mean(0) > 0.01)[0]

    def __call__(self, A):
        Z = np.clip((A - self.mu) / self.sd, -6, 6)
        return np.hstack([np.nan_to_num(Z), np.isnan(A[:, self.flag]).astype(np.float32)]).astype(np.float32)


def train_net(arrs, tr, va, y, n_div, epochs, seed, kind, n_players, log=None, cfg=None):
    cfg = cfg or {}
    torch.manual_seed(seed)
    np.random.seed(seed)
    sc = Scaler(arrs["tab"][tr])
    T = lambda idx: torch.from_numpy(sc(arrs["tab"][idx]))
    full = kind == "full"
    # a player gets his own vector only if he started at least 20 of the TRAINING matches; everyone
    # else (including players who first appear in the season being predicted) shares vector 1
    remap = np.arange(max(n_players, 2))
    if full:
        cnt = np.bincount(arrs["ids"][tr].ravel(), minlength=len(remap))
        remap = np.where(cnt >= 20, remap, 1)
        remap[0] = 0
    net = Net(T(tr[:2]).shape[1], n_div, arrs["seq"].shape[-1] if (full and cfg.get("seq", True)) else 0,
              n_players if (full and cfg.get("xi", True)) else 0, use_ids=cfg.get("ids", True), id_drop=cfg.get("id_drop", 0.15))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    steps = epochs * (len(tr) // 256 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    lossf = nn.CrossEntropyLoss()

    # every array becomes one tensor up front; a batch is then a plain index
    full_t = {"tab": torch.from_numpy(sc(arrs["tab"])), "div": torch.from_numpy(arrs["div"])}
    if full:
        full_t.update(seq=torch.from_numpy(arrs["seq"]), ids=torch.from_numpy(remap[arrs["ids"]]).long(),
                      num=torch.from_numpy(arrs["num"]), pos=torch.from_numpy(arrs["pos"]).long())

    if full and not cfg.get("seq", True):
        full_t.pop("seq")
    if full and not cfg.get("xi", True):
        for k_ in ("ids", "num", "pos"):
            full_t.pop(k_)

    def batch(idx):
        i = torch.from_numpy(np.asarray(idx))
        return {k: v[i] for k, v in full_t.items()}

    def predict(idx):
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 4096):
                out.append(torch.softmax(net(**batch(idx[i:i + 4096])), 1).numpy())
        return np.concatenate(out)

    yt = torch.from_numpy(y.astype(np.int64))
    curve = []
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = lossf(net(**batch(idx)), yt[idx])
            loss.backward()
            opt.step()
            sched.step()
        if va is not None:
            curve.append(float(ev.logloss_each(predict(va), y[va]).mean()))
            if log:
                print("    %s seed %d epoch %d valid %.4f" % (log, seed, ep + 1, curve[-1]), flush=True)
    return predict, curve


def run(S, arrs, kind, n_players, tag, seeds=(0, 1, 2)):
    y, n_div = S.y, int(arrs["div"].max()) + 1
    elig = S.played & (S.m["tier"].to_numpy() <= 2)
    tr = np.where((S.season >= ev.TRAIN_FROM) & (S.season < ev.VALID) & elig)[0]
    va = np.where((S.season == ev.VALID) & S.scope)[0]
    best = None
    for epochs in (6, 10, 16):
        t = time.time()
        _, curve = train_net(arrs, tr, va, y, n_div, epochs, 0, kind, n_players)
        print("  %s epochs=%d valid %.4f (%.0fs)" % (tag, epochs, curve[-1], time.time() - t), flush=True)
        if best is None or curve[-1] < best[0]:
            best = (curve[-1], epochs)
    epochs = best[1]

    def fp(tr_idx, te_idx, name):
        if name not in NN_FOLDS:
            return np.full((len(te_idx), 3), np.nan)
        P = np.zeros((len(te_idx), 3))
        for seed in seeds:
            predict, _ = train_net(arrs, tr_idx, None, y, n_div, epochs, seed, kind, n_players)
            P += predict(te_idx) / len(seeds)
        return P
    return ev.walk_forward(fp, S.season, elig), {"epochs": epochs}


V2_CONFIGS = {"seq+players_anon": dict(seq=True, xi=True, ids=False),
              "players_anon": dict(seq=False, xi=True, ids=False),
              "seq": dict(seq=True, xi=False),
              "seq+players_named_dropout": dict(seq=True, xi=True, ids=True, id_drop=0.5)}


def run_v2(S, arrs, n_players):
    """Round 3b: the registered profile net overfits (validation gets worse with every epoch after the
    sixth). Here its parts are tried apart and for fewer epochs; the validation season picks one."""
    y, n_div = S.y, int(arrs["div"].max()) + 1
    elig = S.played & (S.m["tier"].to_numpy() <= 2)
    tr = np.where((S.season >= ev.TRAIN_FROM) & (S.season < ev.VALID) & elig)[0]
    va = np.where((S.season == ev.VALID) & S.scope)[0]
    best, grid = None, {}
    for name, cfg in V2_CONFIGS.items():
        for epochs in (3, 6):
            t = time.time()
            _, curve = train_net(arrs, tr, va, y, n_div, epochs, 0, "full", n_players, cfg=cfg)
            grid["%s|%d" % (name, epochs)] = curve[-1]
            print("  v2 %-28s epochs=%d valid %.4f (%.0fs)" % (name, epochs, curve[-1], time.time() - t), flush=True)
            if best is None or curve[-1] < best[0]:
                best = (curve[-1], name, epochs)
    _, name, epochs = best
    cfg = V2_CONFIGS[name]

    def fp(tr_idx, te_idx, fold):
        if fold not in NN_FOLDS:
            return np.full((len(te_idx), 3), np.nan)
        P = np.zeros((len(te_idx), 3))
        for seed in (0, 1, 2):
            predict, _ = train_net(arrs, tr_idx, None, y, n_div, epochs, seed, "full", n_players, cfg=cfg)
            P += predict(te_idx) / 3
        return P
    return ev.walk_forward(fp, S.season, elig), {"config": name, "epochs": epochs, "valid_grid": grid}


def main():
    S = Setup()
    os.makedirs(OUT, exist_ok=True)
    res = os.path.join(OUT, "results.json")
    _, mk, _ = S.best_market()
    X = S.X.copy()
    lu_path = os.path.join(DATA, "lineup_features.parquet")
    if os.path.exists(lu_path):
        X = X.merge(pd.read_parquet(lu_path), on="mid", how="left")
    cols = [c for c in X.columns if c not in ("mid", "div_code")]
    arrs = {"tab": X[cols].to_numpy(dtype=np.float32), "div": X["div_code"].to_numpy().astype(np.int64),
            "seq": build_sequences(S)}
    xi_path = os.path.join(DATA, "xi_arrays.npz")
    n = len(S.m)
    if os.path.exists(xi_path):
        z = np.load(xi_path)
        arrs.update(ids=z["ids"], num=z["num"], pos=z["pos"].astype(np.int64))
        n_players = int(z["n_players"])
    else:
        arrs.update(ids=np.zeros((n, 2, 11), np.int32), num=np.zeros((n, 2, 11, 3), np.float32), pos=np.zeros((n, 2, 11), np.int64))
        n_players = 2
    preds = {}
    if "--v2" in sys.argv:
        P, info = run_v2(S, arrs, n_players)
        r = ev.report("r3_nn_profiles_v2", P, S.y, S.season, S.scope, mk, info)
        ev.show(r); ev.save_result(res, r)
        np.savez_compressed(os.path.join(OUT, "preds_round3b.npz"), mid=S.m["mid"].to_numpy(), r3_nn_profiles_v2=P)
        return
    for kind, name in (("tab", "r3_nn_tab"), ("full", "r3_nn_full")):
        P, info = run(S, arrs, kind, n_players, name)
        r = ev.report(name, P, S.y, S.season, S.scope, mk, info)
        ev.show(r); ev.save_result(res, r); preds[name] = P
    np.savez_compressed(os.path.join(OUT, "preds_round3.npz"), mid=S.m["mid"].to_numpy(), **preds)


if __name__ == "__main__":
    main()
