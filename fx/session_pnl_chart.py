"""Cumulative P&L of the session rule: sell EUR/USD at the 09:00 UTC bid, buy back at the 12:00 UTC ask, weekdays.

Same prices and rule as session.py, on every year 2003-2026. Writes results/session_pnl.png and session_daily.csv.
"""
import os, numpy as np, polars as pl, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

D = "/data/m1"
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FEE_BP = 0.45  # Hyperliquid taker fee per side, basis points


def bars(side, years):
    df = pl.concat([pl.read_csv(f"{D}/EURUSD_{y}_{side}.csv.gz") for y in years])
    return dict(zip(df["timestamp"].to_numpy() // 1000, df["open"].to_numpy()))


years = range(2003, 2027)
bid, ask = bars("bid", years), bars("ask", years)
rows = []
for d in np.arange(np.datetime64("2003-01-01"), np.datetime64("2026-11-20")):
    if (d.astype(np.int64) + 3) % 7 >= 5:
        continue
    t9 = int(d.astype("datetime64[s]").astype(np.int64)) + 9 * 3600
    t12 = t9 + 3 * 3600
    if t9 in bid and t12 in ask:
        p = (bid[t9] - ask[t12]) * 1e4
        rows.append((d, p, p - 2 * FEE_BP * bid[t9]))
day = np.array([r[0] for r in rows]).astype("datetime64[D]")
pnl = np.array([r[1] for r in rows]); net = np.array([r[2] for r in rows])
pl.DataFrame({"date": day.astype(str), "pips_fx_spread": pnl, "pips_hl_fee": net}).write_csv(f"{RES}/session_daily.csv")

cum, cumn = np.cumsum(pnl), np.cumsum(net)
dt = day.astype("datetime64[ms]").astype(object)

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 7.6), height_ratios=[2.3, 1], dpi=200)

periods = [("2003-01-01", "2013-01-01", "2003-12\nuntouched (backward)", "#f2f2f2"),
           ("2013-01-01", "2020-01-01", "2013-19\ndesign", "#ffffff"),
           ("2020-01-01", "2022-01-01", "2020-21\nvalidation", "#f2f2f2"),
           ("2022-01-01", "2022-07-11", "", "#ffffff"),
           ("2022-07-11", "2026-11-20", "Jul 2022 - Nov 2026\nuntouched test", "#e8f1fc")]
for a, b, lab, c in periods:
    x0, x1 = np.datetime64(a).astype(object), np.datetime64(b).astype(object)
    ax.axvspan(x0, x1, color=c, lw=0, zorder=0)
    if lab:
        ax.text(x0 + (x1 - x0) / 2, 0.97, lab, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8.5, color=INK2)

ax.axhline(0, color="#bbbbbb", lw=1, zorder=1)
ax.plot(dt, cum, color=BLUE, lw=2, zorder=3, label="At the FX spread (Dukascopy bid/ask)")
ax.plot(dt, cumn, color=ORANGE, lw=2, ls=(0, (4, 2)), zorder=3, label="Plus Hyperliquid taker fee (0.45 bp a side)")
ax.text(dt[-1], cum[-1], f"  {cum[-1]:+,.0f}", color=INK, va="center", fontsize=9)
ax.text(dt[-1], cumn[-1], f"  {cumn[-1]:+,.0f}", color=INK, va="center", fontsize=9)
ax.set_ylabel("Cumulative pips (1 lot = $10 a pip)")
ax.set_title("EUR/USD session rule: sell 09:00 UTC, buy back 12:00 UTC, every weekday, 2003 - Nov 2026",
             loc="left", fontsize=12, color=INK, pad=10)
ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.62), frameon=False, fontsize=9)
ax.set_ylim(min(cumn.min(), 0) - 300, cum.max() * 1.18)

# per-year mean pips/day
yr = day.astype("datetime64[Y]").astype(int) + 1970
ys = np.arange(2003, 2027)
m = np.array([pnl[yr == y].mean() for y in ys])
ycol = ["#257de0" if y != 2022 else "#257de0" for y in ys]
bx.bar([np.datetime64(f"{y}-07-01").astype(object) for y in ys], m, width=300, color=BLUE, zorder=3)
bx.axhline(0, color="#bbbbbb", lw=1, zorder=2)
for y, v in zip(ys, m):
    bx.text(np.datetime64(f"{y}-07-01").astype(object), v + (0.15 if v >= 0 else -0.15), f"{v:+.1f}",
            ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK2)
bx.set_ylabel("Mean pips a day\nat the FX spread")
bx.set_ylim(min(m.min() - 0.8, -0.5), m.max() + 1.0)

for a in (ax, bx):
    a.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color("#cccccc")
    a.xaxis.set_major_locator(mdates.YearLocator(2)); a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a.set_xlim(np.datetime64("2002-10-01").astype(object), np.datetime64("2027-06-01").astype(object))
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
fig.text(0.01, 0.005, "Prices: Dukascopy 1-minute bid/ask opens. Short at the 09:00 bid, cover at the 12:00 ask, so the spread is paid. "
         "No leverage, no compounding, one fixed size. 2022 H1 was seen during design.", fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 1))
os.makedirs(RES, exist_ok=True)
fig.savefig(f"{RES}/session_pnl.png", facecolor="white")

# summary
def dd(c):
    return (c - np.maximum.accumulate(np.concatenate([[0], c]))[1:]).min()
for a, b, lab, _ in periods:
    k = (day >= np.datetime64(a)) & (day < np.datetime64(b))
    if k.sum():
        print(f"{a}..{b}: days {k.sum()}, total {pnl[k].sum():+.0f} pips (HL fee {net[k].sum():+.0f}), "
              f"mean {pnl[k].mean():+.2f}/day, maxDD {dd(np.cumsum(pnl[k])):.0f}, win {np.mean(pnl[k]>0):.0%}")
print(f"ALL: days {len(pnl)}, total {pnl.sum():+.0f}, HL {net.sum():+.0f}, maxDD {dd(cum):.0f}, maxDD HL {dd(cumn):.0f}")
