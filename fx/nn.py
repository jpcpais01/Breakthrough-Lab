"""Neural net on the raw 1-second tape plus the hand-made features, all horizons at once.

Input at decision second t:
  tape    last W seconds of [mid change, spread, book imbalance, log ticks, log age], mid change divided by
          the hour's realised volatility so every regime looks alike
  context the 41 hand-made features, standardised
Output: the next 10 s, 60 s, 300 s mid change, in units of that volatility (multiplied back for scoring).

Usage: python fx/nn.py <name> [--test] [--every N] [--epochs E] [--width C] [--window W] [--no-tape]
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn as nn
from common import load, skill, trade, trade_summary, price_level, HORIZONS, GRID_DIR, SPLITS

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--test", action="store_true")
ap.add_argument("--every", type=int, default=3)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--window", type=int, default=256)
ap.add_argument("--no-tape", action="store_true")
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
torch.set_num_threads(4)
W = args.window
fit_part, eval_part = ("trainval", "test") if args.test else ("train", "val")


class Tape:
    """Per-second channels of several years in one array; rows addressed by (year offset + grid index)."""
    def __init__(self, years):
        chans, self.off, o = [], {}, 0
        for y in years:
            g = np.load(f"{GRID_DIR}/grid_{y}.npz")
            mid = (g["bid"] + g["ask"]) / 2 * 1e4
            d = np.diff(mid, prepend=mid[0]); d[np.diff(g["t"], prepend=g["t"][0]) != 1] = 0
            spr = (g["ask"] - g["bid"]) * 1e4
            bv, av = g["bv"].astype(np.float64), g["av"].astype(np.float64)
            imb = (bv - av) / np.maximum(bv + av, 1e-9)
            c = np.stack([d, spr - 0.3, imb, np.log1p(g["n"].astype(np.float64)) - 0.6,
                          np.log1p(np.minimum(g["age"], 600)) - 1.0], 1).astype(np.float32)
            chans.append(c); self.off[y] = o; o += len(c)
        self.x = np.concatenate(chans)

    def windows(self, rows, scale):
        ix = rows[:, None] + np.arange(-W + 1, 1)[None, :]
        w = self.x[ix]                                  # (B, W, 5)
        w[:, :, 0] /= scale[:, None]
        return w


def rows_of(d, tape):
    return np.array([tape.off[y] for y in d["year"]], np.int64) + d["idx"]


class Net(nn.Module):
    def __init__(self, n_ctx, C=32, tape=True):
        super().__init__()
        self.tape = tape
        if tape:
            layers, cin = [], 5
            for dil in [1, 2, 4, 8, 16, 32, 64]:
                layers += [nn.Conv1d(cin, C, 3, dilation=dil), nn.GELU()]
                cin = C
            self.conv = nn.Sequential(*layers)
        self.ctx = nn.Sequential(nn.Linear(n_ctx, 64), nn.GELU())
        self.head = nn.Sequential(nn.Linear(64 + (2 * C if tape else 0), 64), nn.GELU(), nn.Linear(64, len(HORIZONS)))

    def forward(self, w, c):
        z = [self.ctx(c)]
        if self.tape:
            h = self.conv(w.transpose(1, 2))           # (B, C, W - receptive + 1), causal by construction
            z += [h[:, :, -1], h.mean(2)]               # last state and an average over the window
        return self.head(torch.cat(z, 1))


def main():
    t0 = time.time()
    tr, ev = load(fit_part, every=args.every), load(eval_part)
    y0, y1 = SPLITS[fit_part]; e0, e1 = SPLITS[eval_part]
    tape = None if args.no_tape else Tape(sorted(set(range(y0, y1 + 1)) | set(range(e0, e1 + 1))))
    names = tr["names"]
    vol_i = names.index("rv_3600")
    mu, sd = tr["X"].mean(0), tr["X"].std(0) + 1e-6
    def prep(d):
        c = ((d["X"] - mu) / sd).clip(-8, 8).astype(np.float32)
        scale = np.maximum(d["X"][:, vol_i], 0.2).astype(np.float32)     # pips per sqrt(minute)
        y = np.stack([d[f"y{h}"] / (scale * np.sqrt(h / 60)) for h in HORIZONS], 1).clip(-6, 6).astype(np.float32)
        return c, scale, y
    ctr, str_, ytr = prep(tr); cev, sev, yev = prep(ev)
    rtr = rows_of(tr, tape) if tape else None
    rev = rows_of(ev, tape) if tape else None
    print(f"[{args.name}] fit {len(ctr):,} eval {len(cev):,} load {time.time()-t0:.0f}s", flush=True)

    net = Net(ctr.shape[1], args.width, tape is not None)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    B = 1024
    steps = args.epochs * (len(ctr) // B)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    hold = np.random.default_rng(1).choice(len(cev), 100_000, replace=False)   # quick monitor on eval part

    def predict(c, s, rows):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(c), 8192):
                w = torch.from_numpy(tape.windows(rows[i:i+8192], s[i:i+8192])) if tape else None
                out.append(net(w, torch.from_numpy(c[i:i+8192])).numpy())
        net.train()
        return np.concatenate(out)

    step = 0
    for ep in range(args.epochs):
        perm = np.random.permutation(len(ctr))
        tl, te = 0.0, time.time()
        for bi in range(len(ctr) // B):
            b = perm[bi * B:(bi + 1) * B]
            w = torch.from_numpy(tape.windows(rtr[b], str_[b])) if tape else None
            p = net(w, torch.from_numpy(ctr[b]))
            loss = ((p - torch.from_numpy(ytr[b])) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            tl += loss.item()
            if (bi + 1) % 1000 == 0:
                print(f"  ep{ep} {bi+1}/{len(ctr)//B} loss {tl/1000:.5f} {1000*B/(time.time()-te):.0f}/s", flush=True)
                tl, te = 0.0, time.time()
        ph = predict(cev[hold], sev[hold], rev[hold] if tape else None)
        r = [1 - ((yev[hold][:, k] - ph[:, k]) ** 2).sum() / (yev[hold][:, k] ** 2).sum() for k in range(3)]
        print(f"  epoch {ep}: eval-sample R2 (vol units) " + " ".join(f"{h}s {x*100:+.3f}%" for h, x in zip(HORIZONS, r)), flush=True)

    pz = predict(cev, sev, rev)
    price = price_level(ev)
    preds, results = {}, {}
    for k, h in enumerate(HORIZONS):
        f = pz[:, k] * sev * np.sqrt(h / 60)
        preds[f"nn{h}"] = f
        sk = skill(ev, f, h)
        row = {"skill": {a: (b.tolist() if hasattr(b, "tolist") else b) for a, b in sk.items()}, "trade": {}}
        line = []
        for cost in ["C0", "C1", "C2"]:
            for kk in [1, 1.5, 2, 3]:
                pnl, tt = trade(ev, f, h, kk, cost, price)
                s = trade_summary(pnl, tt, boot=(cost == "C1"))
                row["trade"][f"{cost}_k{kk}"] = {a: (b.tolist() if hasattr(b, "tolist") else b) for a, b in s.items()}
                if cost == "C1":
                    line.append(f"k{kk}: n={s['n']} {s['mean']:+.3f}" + (f" [{s['ci'][0]:+.2f},{s['ci'][1]:+.2f}]" if 'ci' in s else ""))
        results[f"nn{h}"] = row
        print(f"  h={h:3d} R2={sk['r2']*100:+.3f}% CI={np.round(np.array(sk['r2_ci'])*100,3)} corr={sk['corr']:+.4f} | C1 " + "  ".join(line), flush=True)
    tag = "test" if args.test else "val"
    os.makedirs(RES, exist_ok=True)
    json.dump({"args": vars(args), "results": results}, open(f"{RES}/nn_{args.name}_{tag}.json", "w"), indent=1)
    np.savez(f"/data/preds_nn_{args.name}_{tag}.npz", **preds)
    torch.save(net.state_dict(), f"/data/nn_{args.name}_{tag}.pt")
    print(f"[{args.name}] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
