"""Does the Hyperliquid EUR perp lag the real EUR/USD market by more than its trading cost?

Reads hl_recorder.py output. On a 1-second grid: HL best bid/ask, HL oracle, Binance EUR/USDT mid.
  gap(t) = log HL mid - log Binance mid - basis, basis = trailing 10-minute median of that difference
           (absorbs the USDT/USD basis and funding drift; trailing, so no look-ahead)
Lines fixed before any data exists (2026-12-06):
  - Lead-lag: correlation of the last k seconds of Binance moves with the next h seconds of HL moves.
  - Trade rule: when |gap| > k x (HL spread + 2 x fee), trade HL toward Binance at HL bid/ask 1 s later, exit h s
    later at HL bid/ask, pay the fee both ways. k from {1, 1.5, 2, 3} picked on the first half of the recording.
  - WIN: on the second half, mean net P&L per trade > 0, 95% bootstrap interval over hours above 0, >= 200 trades.
Usage: python fx/hl_lag_test.py <hl_data dir> [fee_bp_per_side=0.45]
"""
import glob, gzip, json, sys
import numpy as np

D = sys.argv[1]
FEE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.45


def read():
    hl, ctx, bn = [], [], []
    for f in sorted(glob.glob(f"{D}/*.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            s, ts, d = r["src"], r["ts"] / 1000, r["data"]
            if s == "hl_book" and d["bids"] and d["asks"]:
                hl.append((ts, float(d["bids"][0]["px"]), float(d["asks"][0]["px"])))
            elif s == "hl_ctx":
                c = d.get("ctx", d)
                if "oraclePx" in c:
                    ctx.append((ts, float(c["oraclePx"]), float(c.get("markPx", "nan"))))
            elif s == "bn_book":
                bn.append((ts, float(d["b"]), float(d["a"])))
    return [np.array(x) for x in (hl, ctx, bn)]


def grid(a, t):
    """Last value at or before each grid second (column 1: on)."""
    j = np.searchsorted(a[:, 0], t, side="right") - 1
    out = a[np.clip(j, 0, len(a) - 1), 1:].copy()
    out[j < 0] = np.nan
    return out


def boot_hours(t, x, n=500):
    hrs = (t // 3600).astype(int)
    u = np.unique(hrs)
    groups = [x[hrs == h] for h in u]
    rng = np.random.default_rng(0)
    m = [np.mean(np.concatenate([groups[i] for i in rng.integers(0, len(u), len(u))])) for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


hl, ctx, bn = read()
t = np.arange(int(max(hl[0, 0], bn[0, 0])) + 600, int(min(hl[-1, 0], bn[-1, 0])))
h_ba, b_ba = grid(hl, t), grid(bn, t)
hmid, bmid = np.log(h_ba.mean(1)) * 1e4, np.log(b_ba.mean(1)) * 1e4     # basis points
hspr = (h_ba[:, 1] - h_ba[:, 0]) / h_ba.mean(1) * 1e4
raw = hmid - bmid
basis = np.array([np.nanmedian(raw[max(0, i - 600):i]) for i in range(len(raw))])   # trailing only
gap = raw - basis
print(f"{len(t)/3600:.1f} h recorded; HL spread median {np.nanmedian(hspr):.2f} bp; |gap| median {np.nanmedian(np.abs(gap)):.2f} bp")
if len(ctx):
    oc = ctx[np.r_[True, np.diff(ctx[:, 1]) != 0]]
    print(f"oracle changes: {len(oc)}, median interval {np.median(np.diff(oc[:, 0])):.1f} s")

print("lead-lag corr(Binance last k s, HL next h s):")
for k in [1, 3, 10, 30]:
    row = []
    for h in [1, 3, 10, 30, 60]:
        x = bmid[k:len(t) - h] - bmid[:len(t) - h - k]
        y = hmid[k + h:] - hmid[k:len(t) - h]
        ok = np.isfinite(x) & np.isfinite(y)
        row.append(f"h{h}: {np.corrcoef(x[ok], y[ok])[0, 1]:+.3f}")
    print(f"  k={k:2d}  " + "  ".join(row))

half = len(t) // 2
for h in [3, 10, 30, 60]:
    res = {}
    for k in [1, 1.5, 2, 3]:
        thr = k * (hspr + 2 * FEE)
        side = np.where(gap > thr, -1, np.where(gap < -thr, 1, 0))
        pnl, tt, free = [], [], 0
        for i in np.nonzero(side)[0]:
            if i < free or i + 1 + h >= len(t):
                continue
            e, x = h_ba[i + 1], h_ba[i + 1 + h]
            p = (x[0] - e[1]) if side[i] > 0 else (e[0] - x[1])
            pnl.append(p / e.mean() * 1e4 - 2 * FEE); tt.append(t[i]); free = i + 1 + h
        pnl, tt = np.array(pnl), np.array(tt)
        a, b = tt < t[half], tt >= t[half]
        res[k] = (pnl[a].mean() if a.any() else -np.inf, pnl[b], tt[b])
    kbest = max(res, key=lambda k: res[k][0])
    p, tt = res[kbest][1], res[kbest][2]
    ci = boot_hours(tt, p) if len(p) >= 20 else [np.nan, np.nan]
    win = len(p) >= 200 and ci[0] > 0
    print(f"h={h:2d}s: k={kbest} (first half {res[kbest][0]:+.2f} bp) -> second half n={len(p)} "
          f"mean {p.mean() if len(p) else float('nan'):+.2f} bp [{ci[0]:+.2f}, {ci[1]:+.2f}]  {'WIN' if win else 'no win'}")

# Session rule on Hyperliquid itself: sell at the HL bid at 09:00 UTC, buy back at the HL ask at 12:00 UTC (weekdays).
# Shows what the rule really costs there (HL spread at those minutes) next to the same trade on Binance's book.
day0 = int(t[0] // 86400) * 86400
rows = []
for d in range(day0, int(t[-1]), 86400):
    if ((d // 86400) + 3) % 7 >= 5:
        continue
    i9, i12 = d + 9 * 3600 - t[0], d + 12 * 3600 - t[0]
    if 0 <= i9 < len(t) and 0 <= i12 < len(t) and np.all(np.isfinite(h_ba[[i9, i12]])):
        hl_bp = (h_ba[i9, 0] - h_ba[i12, 1]) / h_ba[i9].mean() * 1e4
        bn_bp = (b_ba[i9, 0] - b_ba[i12, 1]) / b_ba[i9].mean() * 1e4
        rows.append((hl_bp, bn_bp, hspr[i9], hspr[i12]))
if rows:
    r = np.array(rows)
    print(f"session rule on {len(r)} days: HL {r[:, 0].mean():+.2f} bp/day before fees ({r[:, 0].mean() - 2 * FEE:+.2f} after taker fees), "
          f"Binance {r[:, 1].mean():+.2f}; HL spread at 09:00 {np.median(r[:, 2]):.2f} bp, at 12:00 {np.median(r[:, 3]):.2f} bp")
else:
    print("session rule: no weekday 09:00-12:00 UTC window recorded yet")
