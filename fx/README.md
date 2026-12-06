# EUR/USD short-term model

Night of 2026-12-06. Goal: a model that trades EUR/USD at 10-second to minute horizons, ideally on the Hyperliquid EUR
perp, and makes money out of sample after costs. Every line was written in [`PREREG.md`](PREREG.md) (addenda A to J)
before its test ran, and none was moved.

## Headline

1. **Prediction works, trading on it does not.** Ridge, LightGBM, neural nets and their blend all beat a random walk at
   10 s to 15 min on sealed data, but the edge is about 0.05 pips per trade against a 0.3-pip spread, and it fades within
   1 to 3 seconds. Minute-candle models on the untouched 2022-2026 data: same story, and the skill is shrinking.
2. **One thing works, and it is a rule, not a net: sell EUR/USD at 09:00 UTC, buy it back at 12:00 UTC, every weekday.**
   +1.40 pips a day [+0.45, +2.43] after the spread on 1,127 untouched days (Jul 2022 to Nov 2026), and +1.41 [+0.20, +2.63]
   on 2003-2012, also never looked at before the test. Sharpe about 1.25 at an FX broker's spread.
3. **Why:** the euro weakens in the European morning. At mid prices it falls against all five EUR crosses at 09-12 UTC
   (+1.1 bp a day over 2003-2026), but only EUR/USD is cheap enough to trade it.
4. **Not on Hyperliquid's fees.** With its taker fee the rule is about +0.4 bp a day (t = 0.8); limit orders barely help,
   because fills come with adverse moves. Trade it, if at all, where the round trip costs about 0.3 pip.
5. **Hyperliquid itself could not be tested**: its API is blocked from the cloud and from the PC sandbox. A recorder and a
   preregistered lag test are ready ([`hl_recorder.py`](hl_recorder.py), [`hl_lag_test.py`](hl_lag_test.py)).

## Results on sealed or untouched data

| test | sealed data | skill (R² over random walk) | money at the real spread [95%] | verdict |
|---|---|---|---|---|
| Tick model, EUR/USD only (LightGBM + NN blend), 10 s / 1 min / 5 min | ticks, Jan-Jul 2022 | 1 min +0.114% [+0.066, +0.162], above ridge | best: 5 min LightGBM +0.13 pips/trade [-0.25, +0.50] | skill yes, money no |
| + 6 other pairs (triangle gaps) | ticks, Jan-May 2018 | 10 s +0.48% vs +0.26% without, gain [+0.16, +0.27] | at 1 s latency none positive; at 0 ms +0.42 (60 s) | edge only under ~100 ms |
| Minute candles, NN + LightGBM, 1 / 5 / 15 min | 1-min bid/ask, Jul 2022-Nov 2026 | 1 min +0.046% [+0.016, +0.080] (validation 0.198%) | 5 min -0.02 [-0.13, +0.08]; 15 min +0.20 [-0.14, +0.52] | money no |
| Hourly model, 23 years, 3 h holds (ridge, LightGBM, NN, blend) | Jul 2022-Nov 2026 | -0.006% | -0.08 pips/trade [-0.85, +0.66]; 1.5 pips/day worse than the rule | fails |
| **Session rule: sell 09:00, buy 12:00 UTC** | Jul 2022-Nov 2026 | n/a | **+1.40 pips/day [+0.45, +2.43]** | **works** |
| **Same rule, backwards** | 2003-2012 | n/a | **+1.41 pips/day [+0.20, +2.63]** | **holds** |
| Dollar clock: same idea on 3 more USD pairs and Asian hours (7 legs) | Jul 2022-Nov 2026 | n/a | -0.38 bp/leg/day [-0.88, +0.14] | fails |
| EUR crosses 09-12 UTC (5 pairs) | 2003-Nov 2026 | n/a | -0.24 bp/day net; **+1.14 [+0.80, +1.50] at mid** | mechanism yes, tradeable no |

Also failed or ruled out: passive entry on the tick models, 15 and 30-minute holds, shock momentum, the London 4 pm fix
(month-end fade +0.5 pips on only 84 days), filters on the session rule (overnight move, weekday), limit-order execution.
Full numbers: [`results/table.md`](results/table.md) (tick tracks), `results/*.json`.

### The session rule in detail (untouched Jul 2022-Nov 2026 unless said)
- By calendar year, pips/day: 2013 +1.6, 2014 +2.4, 2015 +4.1, 2016 +1.7, 2017 +2.5, 2018 +1.4, 2019 +1.6, 2020 +0.9,
  2021 +1.3, 2022 +5.2, 2023 +1.1, 2024 +0.1, 2025 +1.5, 2026 +1.1. 2003-2012 average +1.41.
- Max drawdown -318 pips; 68% of 53 months positive (worst -107, best +219); 55% of days positive.
- Moving entry or exit by up to 10 minutes keeps it between +0.85 and +1.53. Nearby windows are weaker (10-12 +0.8,
  09-13 +1.0, 08-11 -0.1). It is tied to UTC, not London clock time (London 09-12 with daylight saving: +0.40).
- Costs with Hyperliquid fees, bp/day, 2022-2026: taker +0.38, limit orders +0.43 (se 0.48).

### Latency curve (2018 test, other-pairs blend, spread + 0.035 pip commission per side, pips/trade)
| latency | 0 ms | 100 ms | 250 ms | 500 ms | 1 s |
|---|---|---|---|---|---|
| 10 s hold | +0.22 | -0.24 | -0.33 | -0.35 | -0.34 |
| 60 s hold | +0.42 [+0.05, +0.85] | +0.24 | +0.13 | +0.12 | +0.11 |

## Lessons
- At these horizons the spread, not the model, decides. Measure the gross edge per trade against the cost before
  building anything bigger.
- Structural flows (who has to trade when) beat pattern-mining: the only winner is a published, one-line effect, and
  23 years of hourly data with LightGBM and NNs did not rediscover it out of sample.
- Neural nets here overfit after about one epoch; early stopping on validation and averaging with LightGBM are needed.
- Judge design-period results net of the spread: a gross drift table promised Asian-hour legs that the spread erased.
- Quote-only data cannot simulate passive fills; any fill model is either pessimistic or flattering.

## Data (all free)
- Ticks 2007 to 8 Jul 2022: `git clone --depth 1 -b EURUSD-<year> https://github.com/FX-Data/FX-Data-EURUSD-DS` (other pairs end mid-2018).
- 1-minute bid/ask candles 2003 to Nov 2026, 1,497 instruments:
  `https://github.com/tradesensedev/dukascopy-data/releases/download/m1-<PAIR>/<PAIR>_<year>_<bid|ask>.csv.gz`.
- Hyperliquid, Dukascopy, HistData, Binance and Yahoo are blocked from the cloud container.

## Files
| file | what |
|---|---|
| `PREREG.md` | every line, addenda A-J, with the result written under each |
| `build_grid.py`, `features.py`, `common.py` | ticks to a 1-second grid; causal features; scoring, bootstrap, trade simulator |
| `baselines.py`, `nn.py`, `cross_features.py`, `cross.py`, `sealed.py` | tick models (ridge, LightGBM, NN, other pairs) and the sealed table |
| `ceiling.py`, `latency.py`, `maker.py`, `add_horizons.py`, `long.py` | zero-latency ceiling, latency curve, passive entry, longer holds |
| `m1_features.py`, `m1_models.py` | minute-candle models (track M) |
| `session.py`, `session_robust.py`, `session_jitter.py`, `session_maker.py` | the session rule, its checks and its execution cost |
| `dollar_clock.py`, `euro_crosses.py`, `hours.py` | generalisation, mechanism and the hourly model |
| `hl_recorder.py`, `hl_lag_test.py` | Hyperliquid recorder and lag test (not run live) |

Rerun: `python fx/session.py /data/m1` needs only the minute files; the tick tracks need `build_grid.py` then `features.py`.

## Next, if wanted
1. **Hyperliquid lag test** (the one place a fast-ish edge could still exist): on a PC with open internet, from the repo
   folder, `pip install websockets requests && python fx/hl_recorder.py hl_data` for 3+ trading days, then
   `python fx/hl_lag_test.py hl_data`. Its win line is in the script; it also measures the real EUR perp spread and prices
   the session rule on Hyperliquid's own book.
2. **Session rule, paper first**: a month of paper trades at a broker with about 0.3 pip round trip, before any money.
