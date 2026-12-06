# EUR/USD short-term model

Night of 2026-12-06. Goal: a model that trades EUR/USD at 10-second to minute horizons (ideally on the Hyperliquid EUR perp)
and makes money out of sample, after costs. Lines were written in [`PREREG.md`](PREREG.md) before each model ran and never moved.

## Headline

- **Prediction works, trading on it does not.** Every model (ridge, LightGBM, neural nets, their blend, other currency pairs)
  forecasts the next 10 s to 15 min better than a random walk on sealed data, but the edge is about 0.05 pips per trade
  against a 0.3-pip spread. It fades within one to three seconds, so even a fast retail setup cannot catch it.
- **One thing works: a session rule, not a neural net.** Sell EUR/USD at 09:00 UTC, buy back at 12:00 UTC, every weekday.
  It made **+1.40 pips a day [+0.45, +2.43]** after the spread on 1,127 days it had never seen (Jul 2022 to Nov 2026), and
  **+1.41 [+0.20, +2.63]** on 2003-2012, also never looked at before the test. It is a published effect (currencies weaken
  in their own trading hours, Breedon and Ranaldo 2013). With a Hyperliquid taker fee (0.45 bp per side) it drops to
  +0.4 pips a day, which is not significant.
- **Hyperliquid itself could not be tested**: its API is blocked from the cloud and from the PC sandbox. A recorder and a
  preregistered lag test are ready ([`hl_recorder.py`](hl_recorder.py), [`hl_lag_test.py`](hl_lag_test.py)).

## Results on sealed data

| test | data (sealed part) | skill: R² over random walk [95%] | best trade at the real spread, pips per trade [95%] | verdict |
|---|---|---|---|---|
| Tick model, EUR/USD only (blend of LightGBM and NN) | ticks, Jan to Jul 2022 | 60 s: +0.114% [+0.066, +0.162], above ridge | 300 s: LightGBM +0.13 [-0.25, +0.50]; 60 s blend -0.85 | skill yes, money no |
| Plus 6 other pairs (triangle gaps) | ticks, Jan to May 2018 | 10 s: +0.48% vs +0.26% EUR-only, gain [+0.16, +0.27] | 1 s latency: all intervals include 0 or are below it | edge real, only under ~100 ms |
| Minute candles, NN + LightGBM (João's ask) | 1-min bid/ask, Jul 2022 to Nov 2026, untouched | 1 min: +0.046% [+0.016, +0.080] (validation was 0.198%) | 5 min: -0.02 [-0.13, +0.08]; 15 min: +0.20 [-0.14, +0.52] | skill shrinking, no money |
| **Session rule: sell 09:00, buy 12:00 UTC** | 1-min bid/ask, Jul 2022 to Nov 2026, untouched | n/a | **+1.40 pips/day [+0.45, +2.43]**, Sharpe about 1.25 | **works at FX-broker costs** |
| Same rule, backwards | 2003-2012, untouched | n/a | **+1.41 pips/day [+0.20, +2.63]** | **holds** |
| Dollar clock: same idea on 7 more legs (4 pairs, Asian + European hours) | 1-min, Jul 2022 to Nov 2026, untouched | n/a | basket -0.38 bp/leg/day [-0.88, +0.14] | fails |

Full tables: [`results/table.md`](results/table.md) (tick tracks), `results/m1_test.json`, `results/sealed.json`.

### Latency curve (2018 test, other-pairs blend, cost = spread + 0.035 pip commission per side)
| latency | 0 ms | 100 ms | 250 ms | 500 ms | 1 s |
|---|---|---|---|---|---|
| 10 s hold | +0.22 | -0.24 | -0.33 | -0.35 | -0.34 |
| 60 s hold | +0.42 [+0.05, +0.85] | +0.24 | +0.13 | +0.12 | +0.11 |

### Session rule by calendar year (pips per day at the spread)
2003-2012 +1.41 on average · 2013 +1.6 · 2014 +2.4 · 2015 +4.1 · 2016 +1.7 · 2017 +2.5 · 2018 +1.4 · 2019 +1.6 · 2020 +0.9 ·
2021 +1.3 · 2022 +5.2 · 2023 +1.1 · 2024 +0.1 · 2025 +1.5 · 2026 +1.1 (to 19 Nov).
Nearby windows are weaker (10-12 UTC +0.8, 09-13 +1.0, 08-11 -0.1), and the mirror half of the published pattern (buy in
US hours) does not hold. Filters (overnight move, day of week) add nothing on 2003-2019, so the rule stays bare.

On the untouched period: max drawdown -318 pips, 68% of 53 months positive (worst -107, best +219), win rate 55%.
Shifting entry or exit by up to 10 minutes keeps it between +0.85 and +1.53 pips/day, so it is not one lucky minute.
Oddly it is tied to UTC, not London clock time (09-12 London with daylight saving: +0.40), so the mechanism is not pinned down.

**It does not generalise to a "dollar clock".** The same two windows (sell USD 01-04 UTC, buy USD 09-12 UTC) on GBP/USD,
USD/CHF, USD/JPY and EUR/USD in Asian hours, preregistered as one basket, lost -0.38 bp per leg per day [-0.88, +0.14] on
the untouched years: Asian-hour spreads eat those legs, and the other pairs' European legs are near zero. The EUR/USD
morning leg is the only survivor, so treat it as one specific, twice-confirmed effect, not a law.

## What worked
- Honest plumbing: 1-second grid from ticks, causal features, purge gaps, entry 1 s after the decision at the real bid/ask.
- Triangle gaps (EUR/USD against EUR/GBP x GBP/USD and EUR/JPY / USD/JPY) are the strongest short-term feature found.
- Averaging LightGBM with an early-stopped NN beats either alone (they agree only 0.57 to 0.78).
- Looking for structural edges (fixed flows, sessions) instead of more model capacity.

## What did not
- Every taker strategy at 10 s to 30 min, at every threshold, on both sealed tick tests and the untouched minute test.
- Passive (limit-order) entry: with quote data, a fill is the same event as the price moving against you, so it loses more.
- The NN alone: overfits after one epoch; with early stopping it is level with or below LightGBM.
- A 1-second dilated convolution on CPU (1,000 samples/s): replaced by a multi-resolution tape (300,000 samples/s).
- Shock momentum, the London 4 pm fix (month-end fade +0.5 pips on 84 days, too few), 15 and 30-minute holds.
- Skill decays over time: minute-model R² fell from 0.20% (2020-21) to 0.05% (2022-26).

## Data (all free)
- Ticks 2007 to 8 Jul 2022: `git clone --depth 1 -b EURUSD-<year> https://github.com/FX-Data/FX-Data-EURUSD-DS` (other pairs to mid-2018).
- 1-minute bid/ask candles 2003 to Nov 2026, 1,497 instruments:
  `https://github.com/tradesensedev/dukascopy-data/releases/download/m1-<PAIR>/<PAIR>_<year>_<bid|ask>.csv.gz`.
- Hyperliquid and Dukascopy's own servers are blocked from the cloud container.

## Rerun
```
python fx/build_grid.py /data/raw /data/grid 2013 ... 2022       # ticks -> 1 s grid
python fx/features.py /data/grid /data/feat 2013 ... 2022        # tick features
python fx/baselines.py [--test]; python fx/nn.py mlp_es --every 2 --epochs 2 [--test --epochs 0.92]
python fx/cross_features.py ...; python fx/cross.py [--test]; python fx/nn.py xmlp --cross ...
python fx/sealed.py; python fx/latency.py /data/raw
python fx/m1_features.py /data/m1; python fx/m1_models.py [--test]
python fx/session.py /data/m1; python fx/session_robust.py; python fx/session_jitter.py; python fx/dollar_clock.py
```

## Next, if wanted
1. **Hyperliquid lag test** (the one place a fast-ish edge could exist): on a PC with open internet,
   `pip install websockets requests && python fx/hl_recorder.py hl_data`, leave it 3+ trading days, then
   `python fx/hl_lag_test.py hl_data`. Win line is in the script. It also measures the EUR perp's real spread and prices
   the session rule on Hyperliquid's own book at 09:00 and 12:00 UTC.
2. **Session rule, paper first**: one month of paper trades on the venue you would use. Secondary sources (not the official
   docs) put trade.xyz growth-mode fees at roughly 0.45-0.9 bp taker and far less for makers: as a taker the rule's
   +1.2 bp/day shrinks to about +0.3 before Hyperliquid's own spread, so on Hyperliquid it needs limit (maker) orders.
