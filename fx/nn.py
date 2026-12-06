"""Neural net on the raw 1-second tape plus the hand-made features, all horizons at once.

Input at decision second t:
  tape    last W seconds of [mid change, spread, book imbalance, log ticks, log age], mid change divided by
          the hour's realised volatility so every regime looks alike
  context the 41 hand-made features, standardised
Output: the next 10 s, 60 s, 300 s mid change, in units of that volatility (multiplied back for scoring).

Usage: python fx/nn.py <name> [--test] [--every N] [--epochs E] [--width C] [--no-tape]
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
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--no-tape", action="store_true")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=1e-2)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--raw", action="store_true", help="fit raw pip moves (the scoring scale) instead of volatility units")
ap.add_argument("--cross", action="store_true", help="track A: add other pairs, 2013-2016 / 2017 (test 2018)")
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
torch.set_num_threads(4)
fit_part, eval_part = ("trainval", "test") if args.test else ("train", "val")
if args.cross:
    fit_part, eval_part = "x" + fit_part, "x" + eval_part


OFFS = np.array([0, 1, 2, 3, 5, 8, 12, 18, 27, 40, 60, 90, 135, 200, 300, 450, 675, 1000, 1500, 2250, 3600])


def log_tape(d):
    """Multi-resolution tape: one block per interval [t-OFFS[k+1], t-OFFS[k]], fine near now, coarse far back.
    Per block: mid change, mean spread, mean book imbalance, tick rate. Built from cumulative sums, so cheap."""
    out = np.zeros((len(d["t"]), len(OFFS) - 1, 4), np.float32)
    for y in np.unique(d["year"]):
        m = np.nonzero(d["year"] == y)[0]
        g = np.load(f"{GRID_DIR}/grid_{y}.npz")
        t = g["t"]
        mid = (g["bid"] + g["ask"]) / 2 * 1e4
        spr = (g["ask"] - g["bid"]) * 1e4
        bv, av = g["bv"].astype(np.float64), g["av"].astype(np.float64)
        cs = [np.cumsum(spr), np.cumsum((bv - av) / np.maximum(bv + av, 1e-9)), np.cumsum(g["n"].astype(np.float64))]
        tt = d["t"][m]
        ix = [np.searchsorted(t, tt - o, side="right") - 1 for o in OFFS]
        for k in range(len(OFFS) - 1):
            a, b = ix[k + 1], ix[k]
            L = np.maximum(b - a, 1)
            out[m, k, 0] = mid[b] - mid[a]
            for c in range(3):
                out[m, k, c + 1] = (cs[c][b] - cs[c][a]) / L
        del g
    return out


class Net(nn.Module):
    def __init__(self, n_ctx, C=32, tape=True):
        super().__init__()
        self.tape = tape
        if tape:
            self.tapenet = nn.Sequential(nn.Linear((len(OFFS) - 1) * 4, 4 * C), nn.GELU(), nn.Linear(4 * C, 2 * C), nn.GELU())
        self.ctx = nn.Sequential(nn.Linear(n_ctx, 64), nn.GELU(), nn.Dropout(0.1))
        self.head = nn.Sequential(nn.Linear(64 + (2 * C if tape else 0), 128), nn.GELU(),
                                  nn.Linear(128, 64), nn.GELU(), nn.Linear(64, len(HORIZONS)))

    def forward(self, w, c):
        z = [self.ctx(c)]
        if self.tape:
            z.append(self.tapenet(w.flatten(1)))
        return self.head(torch.cat(z, 1))


def main():
    t0 = time.time()
    tr, ev = load(fit_part, every=args.every, cross=args.cross), load(eval_part, cross=args.cross)
    names = tr["names"]
    vol_i = names.index("rv_3600")
    mu, sd = np.nanmean(tr["X"], 0), np.nanstd(tr["X"], 0) + 1e-6
    def prep(d):
        c = np.nan_to_num(((d["X"] - mu) / sd).clip(-8, 8)).astype(np.float32)
        scale = np.maximum(d["X"][:, vol_i], 0.2).astype(np.float32)     # pips per sqrt(minute)
        if args.raw:
            scale = np.full(len(scale), 0.9, np.float32)                  # one fixed scale: loss on the scoring scale
        y = np.stack([d[f"y{h}"] / (scale * np.sqrt(h / 60)) for h in HORIZONS], 1).clip(-6, 6).astype(np.float32)
        w = None
        if not args.no_tape:
            w = log_tape(d)
            w[:, :, 0] /= scale[:, None]
            w[:, :, 3] = np.log1p(w[:, :, 3])
        return c, scale, y, w
    ctr, str_, ytr, wtr = prep(tr); cev, sev, yev, wev = prep(ev)
    tape = wtr is not None
    if tape:
        wm, ws = wtr.mean(0), wtr.std(0) + 1e-6
        for w in (wtr, wev):                      # in place: these arrays are the largest in memory
            w -= wm; w /= ws; np.clip(w, -8, 8, out=w)
        wtr, wev = wtr.reshape(len(wtr), -1), wev.reshape(len(wev), -1)
    for d in (tr, ev):
        d.pop("X")
    print(f"[{args.name}] fit {len(ctr):,} eval {len(cev):,} load {time.time()-t0:.0f}s", flush=True)

    net = Net(ctr.shape[1], args.width, tape)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    B = 1024
    steps = max(1, int(args.epochs * (len(ctr) // B)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    hold = np.random.default_rng(1).choice(len(cev), 200_000, replace=False)   # quick monitor on eval part

    def predict(c, w):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(c), 16384):
                out.append(net(torch.from_numpy(w[i:i+16384]) if tape else None,
                               torch.from_numpy(c[i:i+16384])).numpy())
        net.train()
        return np.concatenate(out)

    def hold_score():
        """Validation-sample R² on the scoring scale (raw pips), summed over horizons: drives early stopping."""
        ph = predict(cev[hold], wev[hold] if tape else None)
        tot = []
        for k, h in enumerate(HORIZONS):
            f = ph[:, k] * sev[hold] * np.sqrt(h / 60)
            y = yev[hold][:, k] * sev[hold] * np.sqrt(h / 60)
            b = np.sum(f * y) / np.sum(f * f)          # scale-free: judge direction and ranking, not size
            tot.append(1 - np.sum((y - b * f) ** 2) / np.sum(y ** 2))
        return float(np.sum(tot)), tot

    step, best, best_state, best_step = 0, -1e9, None, 0
    for ep in range(int(np.ceil(args.epochs))):
        perm = np.random.permutation(len(ctr))
        tl, te = 0.0, time.time()
        for bi in range(len(ctr) // B):
            b = perm[bi * B:(bi + 1) * B]
            w = torch.from_numpy(wtr[b]) if tape else None
            p = net(w, torch.from_numpy(ctr[b]))
            loss = ((p - torch.from_numpy(ytr[b])) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            tl += loss.item()
            if step >= steps:
                break
            if (bi + 1) % 1000 == 0 and not args.test:
                sc, parts = hold_score()
                if sc > best:
                    best, best_state, best_step = sc, {k: v.clone() for k, v in net.state_dict().items()}, step
                print(f"  ep{ep} {bi+1}/{len(ctr)//B} loss {tl/1000:.5f} {1000*B/(time.time()-te):.0f}/s "
                      f"hold R2 " + " ".join(f"{x*100:+.3f}%" for x in parts) + (" *" if sc == best else ""), flush=True)
                tl, te = 0.0, time.time()
    if best_state is not None:
        net.load_state_dict(best_state)
        print(f"  best at step {best_step} = {best_step / (len(ctr) // B):.2f} epochs (use as --epochs for --test)", flush=True)

    # one slope per horizon, fitted on training rows, so forecasts are in honest pips (vol-unit training
    # overstates moves in wild markets)
    cal = np.random.default_rng(2).choice(len(ctr), min(len(ctr), 1_000_000), replace=False)
    pc = predict(ctr[cal], wtr[cal] if tape else None)
    beta = {}
    for k, h in enumerate(HORIZONS):
        fc = pc[:, k] * str_[cal] * np.sqrt(h / 60)
        yc = tr[f"y{h}"][cal]
        beta[h] = float(np.sum(fc * yc) / np.sum(fc * fc))
    print("  calibration slopes " + " ".join(f"{h}s {b:.3f}" for h, b in beta.items()), flush=True)
    pz = predict(cev, wev)
    price = price_level(ev)
    preds, results = {}, {}
    for k, h in enumerate(HORIZONS):
        f = beta[h] * pz[:, k] * sev * np.sqrt(h / 60)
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
    json.dump({"args": vars(args), "beta": beta, "best_epochs": best_step / (len(ctr) // B), "results": results}, open(f"{RES}/nn_{args.name}_{tag}.json", "w"), indent=1)
    np.savez(f"/data/preds_nn_{args.name}_{tag}.npz", **preds)
    torch.save(net.state_dict(), f"/data/nn_{args.name}_{tag}.pt")
    print(f"[{args.name}] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
