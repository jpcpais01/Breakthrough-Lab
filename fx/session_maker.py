"""Addendum I: what the session rule earns with resting limit orders instead of crossing the spread (cost study)."""
import numpy as np, polars as pl
D = "/data/m1"; THROUGH = 0.1e-4; MAKER, TAKER = 0.03, 0.45   # bp per side
def load(side, y0, y1):
    df = pl.concat([pl.read_csv(f"{D}/EURUSD_{y}_{side}.csv.gz") for y in range(y0, y1 + 1)])
    ts = df["timestamp"].to_numpy() // 1000
    return {c: dict(zip(ts, df[c].to_numpy())) for c in ["open", "high", "low"]}
def study(label, start, end, W):
    y0, y1 = int(start[:4]), int(end[:4]); B, A = load("bid", y0, y1), load("ask", y0, y1)
    days = [int(d.astype("datetime64[s]").astype(np.int64)) for d in np.arange(np.datetime64(start, "D"), np.datetime64(end, "D")) if (d.astype(np.int64) + 3) % 7 < 5]
    taker, maker, fills_in, fills_out = [], [], [], []
    for t in days:
        t9, t12 = t + 9 * 3600, t + 12 * 3600
        if not all(k in B["open"] and k in A["open"] for k in (t9, t12, t9 + W * 60, t12 + W * 60)): continue
        mid0 = (B["open"][t9] + A["open"][t9]) / 2
        taker.append((B["open"][t9] - A["open"][t12]) / mid0 * 1e4 - 2 * TAKER)
        p_in, f_in = A["open"][t9], False                         # sell limit at the ask
        for m in range(W):
            if B["high"].get(t9 + m * 60, -1) >= p_in + THROUGH: f_in = True; break
        entry, fee_in = (p_in, MAKER) if f_in else (B["open"][t9 + W * 60], TAKER)
        p_out, f_out = B["open"][t12], False                      # buy limit at the bid
        for m in range(W):
            if A["low"].get(t12 + m * 60, 9) <= p_out - THROUGH: f_out = True; break
        exit_, fee_out = (p_out, MAKER) if f_out else (A["open"][t12 + W * 60], TAKER)
        maker.append((entry - exit_) / mid0 * 1e4 - fee_in - fee_out); fills_in.append(f_in); fills_out.append(f_out)
    tk, mk = np.array(taker), np.array(maker)
    se = lambda x: x.std() / np.sqrt(len(x))
    print(f"{label:18s} W={W:2d}: taker+HL fee {tk.mean():+.2f} bp/day (se {se(tk):.2f}) | limit orders + HL maker fee {mk.mean():+.2f} (se {se(mk):.2f}) "
          f"| entry filled {np.mean(fills_in):.0%}, exit filled {np.mean(fills_out):.0%}, days {len(mk)}", flush=True)
for W in [5, 15]:
    study("2003-2012", "2003-01-01", "2013-01-01", W)
    study("2013-2021", "2013-01-01", "2022-01-01", W)
    study("2022-07..2026-11", "2022-07-11", "2026-11-20", W)
