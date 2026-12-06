# EUR/USD short-horizon model: preregistration

Written 2026-12-06 ~03:55 UTC, before any model was fitted. These lines do not move.

## Data
- Dukascopy EUR/USD ticks (bid, ask, top-of-book sizes), mirrored on GitHub by `FX-Data/FX-Data-EURUSD-DS`.
  Hyperliquid, Dukascopy and HistData are blocked from the cloud container, so this is the only free tick source we can reach.
- `fx/build_grid.py` turns ticks into a 1-second grid (last quote at or before each second).
- Years 2010-2012 are left out (median spread 0.8-1.0 pip, a different price feed regime).

## Splits (walk-forward, no shuffling)
| part | period | use |
|---|---|---|
| train | 2013-01-01 to 2019-12-31 | fit |
| validation | 2020-01-01 to 2021-12-31 | every choice: features, model, threshold |
| **sealed test** | 2022-01-01 to 2022-07-08 (end of the mirror) | run **once** at the end, after retraining on 2013-2021 |

A one-day gap separates the parts so no label crosses a boundary.

## Task
- Decision points every 10 s when the last tick is at most 60 s old.
- Features use only quotes at or before the decision second `t`.
- Targets: mid-price change over the next h seconds, h in {10, 60, 300}, in pips.

## Baselines
- **B0 random walk**: forecast 0 (never trades). R² is measured against this.
- **B1 ridge** on the same hand-made features as everything else.
- **B2 LightGBM** on the same features.
A neural net is only kept if it beats B1 and B2 on validation.

## Metrics
- Skill: out-of-sample R² = 1 - SSE / sum(y²) (zero forecast = 0), and the correlation of forecast with outcome. 95% intervals by bootstrap over days.
- Trading: at each decision point, if |forecast| > k x (cost of a round trip), open a position for h seconds; no new trade for that horizon while one is open.
  **Entry at the quote 1 s after the decision (latency), exit at the quote h s later**: buy at the ask, sell at the bid.
  k is chosen on validation from {1, 1.5, 2, 3}.
- Cost levels:
  - **C0**: no cost, trade at mid (pure skill, not tradeable).
  - **C1**: cross the real Dukascopy bid/ask, no commission (what an ECN taker pays, slightly generous).
  - **C2 (Hyperliquid)**: C1 + 0.45 bp fee per side (trade.xyz growth-mode taker, the cheapest figure found).

## Win lines (fixed)
- **W1 skill**: on the sealed test, the chosen model's R² at h = 60 s is above 0 and above ridge's, both with 95% intervals that exclude 0.
- **W2 tradeable**: at cost C1, mean net P&L per trade > 0 with the 95% day-bootstrap interval above 0, on at least 500 test trades, for at least one horizon.
- **W3 Hyperliquid**: the same at C2.
- **Kill**: if W2 fails, there is no taker edge on 10 s to 5 min EUR/USD from price and top-of-book data, and that is the result.

## What this cannot test
- Hyperliquid's own book, its oracle lag, or its funding: no Hyperliquid history is reachable for free from here.
- Passive (maker) execution: there is no trade or queue data to simulate fills honestly.

## Addendum A (2026-12-06 04:02 UTC, before any cross-pair model ran): other currency pairs
The mirror has USD/JPY, GBP/USD, USD/CHF, EUR/GBP, EUR/JPY and gold ticks only up to 2018, so this track has its own splits:
train 2013-2016, validation 2017, **sealed test 2018**. Same decision points, targets, costs and trading rule as above.
- Baseline: LightGBM with the EUR/USD-only features, fitted on the same splits.
- **WA1**: adding the other pairs' recent moves and books raises test R² at h = 10 s or 60 s, with a 95% day-bootstrap interval of the gain above 0.
- **WA2**: W2 (net P&L per trade at C1 above 0 with its interval above 0, at least 500 trades) on the 2018 test.
Seen so far when this was written: only the EUR/USD-only ridge and LightGBM results on 2020-2021 validation.

## Addendum B (2026-12-06 04:55 UTC): passive entry, exploratory
Seen before writing this: validation results of ridge, LightGBM, the first NN and track A, all failing W2 at C1 (gross edge
per trade at 1 s latency is below the 0.3-pip spread; the edge decays within 1 to 3 seconds).
Test whether *earning* the spread on entry changes that. Rule: when |forecast| > k x spread, rest a limit order at the
near side of the book (buy at the bid seen 1 s after the decision, sell at the ask), for up to 10 s.
**Fill only if the opposite quote trades through our price by at least 0.1 pip** (conservative: fills come exactly when
the price moves against us). Exit as a taker h seconds after the fill (sell at the bid / buy at the ask).
Baseline: the same rule with the forecast's sign replaced by a coin flip (what passive entry earns without a model).
- **WB**: on the sealed test, mean net P&L per fill > 0 with the 95% day-bootstrap interval above 0, at least 500 fills,
  and above the coin-flip baseline. Fee level for Hyperliquid: + 0.45 bp per side (maker fee assumed equal to the
  growth-mode taker figure, which is pessimistic).
This is an upper bound in one way (no queue: we fill whenever the price trades through) and a lower bound in another
(we never fill when the price only touches our level). Label it exploratory in any report.

## Addendum C (2026-12-06 05:25 UTC): longer holds, exploratory
Seen before writing this: every validation result so far. All lose at C1 for h = 10 s and 60 s; at h = 300 s the strongest
forecasts (k = 3) are slightly positive on both validation sets (LightGBM +0.19 pips, interval includes 0).
Cost is fixed per trade while moves grow with time, so test **h = 900 s and 1800 s** with the same features, LightGBM
settings, trading rule, costs and lines (W2 at C1, W3 at C2). k chosen on 2020-2021, then the sealed 2022 test once.
Horizon targets come from `fx/add_horizons.py`, aligned with the existing decision rows (NaN when the market closes inside the hold).

## Final choices (recorded 2026-12-06 05:11 UTC)
Picked from validation only. Note: the ridge/LightGBM refit on 2013-2021 and its 2022 score ran at 05:07, a few minutes
before this note was written; the choices below follow the validation numbers and no NN or blend had seen 2022.
- Main track chosen model: **mean of LightGBM and the early-stopped NN** (`mlp_es`, 0.92 epochs): validation R² at
  10/60/300 s 0.208/0.167/0.150% against LightGBM 0.147/0.144/0.149%. NN alone (0.140/0.106/0.076%) is below LightGBM, so
  under the original rule the NN alone is not kept.
- Track A chosen model: LightGBM with cross features at 10 s (blend no better), blend with the NN (`xmlp`, 1.96 epochs) at 60 and 300 s.
- Trading threshold k per horizon: the k with the best C1 mean on validation for that model.

## Addendum D (2026-12-06 05:45 UTC): how fast would you need to be? (diagnostic)
Seen before writing this: all sealed results (W1 and WA1 pass, W2/W3/WA2 fail) and one diagnostic with **zero** latency on
the test sets, which turned the track-A blend positive at k = 2 and 3 (10 s: +0.14 and +0.29 pips; 60 s: +0.13 and +0.49).
Because the test sets have now been seen at 0 s and 1 s, nothing here can pass a win line. It measures the latency curve:
entry at the EUR/USD quote in force at t + L, L in {0, 0.1, 0.25, 0.5, 1} s, exit at the quote h s after entry,
k picked on validation separately for each L, C1 costs plus 0.035 pip per side commission (Dukascopy-like ECN).

## Addendum E (2026-12-06 05:55 UTC): minute bars and a fresh, untouched test (2022-07-11 to 2026-11)
New data found: Dukascopy **1-minute bid and ask candles, 2003 to Nov 2026**, for EUR/USD and the six other pairs, as
GitHub release files of `tradesensedev/dukascopy-data`. The 4.4 years after the tick mirror ends have never been looked at.
Nothing below has been computed on them when this was written.

**Track M (minute bars; the "minute candles" model João asked for)**
- Decision at each minute close, when EUR/USD traded in that minute. Features from bars up to that minute only: EUR/USD
  mid returns over 1-240 minutes, realised volatility, range, spread, tick volume, distance to recent highs and lows, round
  numbers, time of day and week; the six other pairs' returns; the two triangle gaps.
- Targets: mid move over the next H = 1, 5, 15 minutes. Trades: enter at the next minute's opening bid/ask, exit at the
  opening bid/ask H minutes later. Same rule (|forecast| > k x spread, k from {1, 1.5, 2, 3} on validation), same costs C1 / C2.
- Splits: train 2013-2019, validation 2020-2021, **sealed test 2022-07-11 to 2026-11-19**, run once.
- Models: ridge (baseline), LightGBM, early-stopped NN, and their blend; the model per horizon is the best validation R².
- **WM1**: test R² at H = 1 min of the chosen model > 0 and above ridge, intervals excluding 0.
- **WM2**: mean net P&L per trade at C1 > 0, interval above 0, at least 500 trades, for some H. **WM3**: the same at C2.

**Track S (session pattern, one fixed rule)**
From the exploration of hourly mean moves (train 2013-2019: 09-12 UTC -0.95, -0.55, -1.00 pips, t = -3.3, -2.0, -3.6;
validation 2020-2021: -0.53, -0.58, -0.31; 2022 H1 was also looked at, so it is not part of the test). This is the published
"currencies weaken in their own trading hours" pattern (Breedon and Ranaldo 2013).
- Rule: every weekday, **sell EUR/USD at 09:00 UTC (bid) and buy back at 12:00 UTC (ask)**. Nothing else.
- **WS**: on 2022-07-11 to 2026-11-19, mean net pips per day > 0 with the 95% interval (bootstrap over weeks) above 0, at C1;
  report C2 too. Over 1,000 days, so the sample line is met by construction.

## Results so far and Addendum F (2026-12-06 05:55 UTC): the session rule on 2003-2012, never looked at
Track M sealed: WM1 pass (R² at 1 min +0.046% [+0.016, +0.080], above ridge), WM2/WM3 fail. Track S sealed: **WS pass**,
+1.40 pips/day [+0.45, +2.43] over 1,127 untouched days at C1 (C2 +0.41 [-0.57, +1.43], not significant).
The same rule (sell 09:00 UTC at the bid, buy 12:00 UTC at the ask, weekdays) has never been computed on 2003-2012.
- **WF**: on 2003-01-01 to 2012-12-31, mean net pips per day at C1 > 0 with the 95% week-bootstrap interval above 0.
**WF result: pass**, +1.41 pips/day [+0.20, +2.63] on 2,520 days of 2003-2012.

## Addendum G (2026-12-06 06:15 UTC): the dollar clock, one hypothesis on four pairs
Design data looked at: 3-hour mid drift by UTC start hour on 2003-2019 for EUR/USD, GBP/USD, USD/CHF, USD/JPY, plus the
earlier hourly EUR/USD tables (2013-2019, 2020-2021, 2022 H1). Pattern: the dollar weakens in Asian hours (01-04 UTC:
EUR/USD +2.3 pips t = 7.8, GBP/USD +2.4, USD/CHF -1.0, USD/JPY -2.2) and strengthens in the European morning (09-12 UTC:
EUR/USD -2.5, GBP/USD -1.1, USD/CHF +1.5, USD/JPY +1.1). Already seen on the untouched period: only the EUR/USD 09-12
leg (passed) and EUR/USD US-hours buys (failed, dropped here).
- Rule, every weekday, same two windows for every pair, no per-pair tuning: **sell the dollar at 01:00 and buy it back at
  04:00 UTC; buy the dollar at 09:00 and sell it at 12:00 UTC.** Entry and exit at the bar-open bid/ask (C1).
- Seven new legs: EUR/USD Asia; GBP/USD, USD/CHF, USD/JPY in both windows. P&L in basis points of price.
- **WG** (primary): on 2022-07-11 to 2026-11-19, the daily equal-weight mean over the seven new legs at C1 > 0 with the 95%
  week-bootstrap interval above 0. Per-leg results and C2 (+0.45 bp per side) are reported, not judged.
**WG result: fail.** Basket of the seven new legs -0.38 bp per leg per day [-0.88, +0.14] at C1 on 2022-07-11 to 2026-11-19.
Asian-hour legs lose after the wider Asian spreads (USD/CHF -1.42, GBP/USD -0.89); European legs of the other pairs are near 0.
Only the EUR/USD 09-12 leg (+1.28 bp, tested alone in addendum E) holds. The 2003-2019 drift table was dominated by the
older years, and it was gross of the spread: a design check of net P&L on 2013-2019 would have flagged the Asian legs.

## Addendum H (2026-12-06 06:00 UTC): mechanism test, euro weakness or dollar strength?
If the 09-12 UTC move is the euro weakening in its own morning, the euro should also fall against other currencies then.
If it is the dollar strengthening, EUR crosses should not move. Never computed before for any period: EUR/GBP, EUR/JPY,
EUR/CHF, EUR/AUD, EUR/CAD at 09-12 UTC (their tick grids were only used as model features, 2013-2018, at second horizons).
- Rule per pair: sell at 09:00 UTC bid, buy back at 12:00 UTC ask, weekdays. P&L in bp of price at C1.
- **WH**: the daily equal-weight basket of the five crosses, over all available years (2003 or 2005 to Nov 2026),
  mean > 0 with the 95% week-bootstrap interval above 0. Per pair and per period (2003-12, 2013-21, 2022-07+) reported.
- Read-out: WH pass and the dollar-side legs near zero (addendum G) = euro-side flow; WH fail = something specific to EUR/USD.
**WH result: fail at C1** (-0.24 bp/day [-0.57, +0.12]): after the crosses' wider spreads nothing is left. **Not a win line,
read after the fact:** at mid prices (no spread) the euro does fall against all five crosses at 09-12 UTC, +1.14 bp/day
[+0.80, +1.50] over 2003-2026, in every period (2003-12 +1.17, 2013-21 +1.24, 2022-26 +0.57). So the mechanism looks like
euro weakness in the European morning, and EUR/USD is the only pair cheap enough to trade it. The effect is shrinking.

## Addendum I (2026-12-06 06:10 UTC): passive execution of the session rule, a cost study (no win line)
The rule's direction is already known on every period, so this only measures costs. At 09:00 rest a sell limit at the ask;
it fills when the bid trades through it by 0.1 pip within W minutes, else sell at the bid at 09:00+W. At 12:00 rest a buy
limit at the bid; it fills when the ask trades through it by 0.1 pip within W minutes, else buy at the ask at 12:00+W.
W in {5, 15}. Fees: Hyperliquid growth-mode maker 0.03 bp, taker 0.45 bp per side (secondary sources). Spread = Dukascopy's.
**I result:** limit orders barely help. 2022-07..2026-11, Hyperliquid fees: taker +0.38 bp/day, limit orders +0.43 (se 0.48);
2013-2021 +0.75 vs +0.80. Fills come with adverse moves that eat most of the saved spread. On Hyperliquid's fees the rule
is about +0.4 bp/day, t = 0.8: not worth trading there. At an FX ECN (0.3 pip spread) it is about +1.2 bp/day.

## Addendum J (2026-12-06 06:20 UTC): an hours-horizon model on 2003+ history
Can a model beat the fixed session rule, learning the time-of-day pattern and anything else from the data?
- Decisions every hour on the hour (UTC) on weekdays. Features from minute closes at or before the decision: hour and day
  of week, EUR/USD moves over 1-72 h, realised volatility, spread, moves of GBP/USD, USD/JPY, USD/CHF, EUR/GBP, EUR/JPY over
  1, 3, 24 h. Target: EUR/USD mid move over the next 3 h. Trade: |forecast| > k x spread, hold 3 h, no overlap, entry at the
  next minute's open bid/ask; k from {1, 2, 3, 5} on validation.
- Train 2003-2019, validation 2020-2021, test 2022-07-11 to 2026-11-19 (the model's own trades there are unseen; the
  session rule's are known). Models: ridge, LightGBM, NN (5-seed average, early stopped), blend; one picked on validation.
- **WJ1**: test mean net pips per trade at C1 > 0, 95% day-bootstrap interval above 0, at least 200 trades.
- **WJ2**: the model's daily P&L minus the session rule's daily P&L on the test > 0, interval above 0.
**J result: WJ1 fail, WJ2 fail.** LightGBM (picked on validation, k = 3): test R² -0.006%, 1,707 trades, -0.08 pips/trade
[-0.85, +0.66]; -0.12 pips/day against the session rule's +1.39 (difference -1.51 [-2.95, -0.16]). Ridge, NN and blend
were worse. With 23 years of hourly data, the learned models do not even recover the one fixed rule.
