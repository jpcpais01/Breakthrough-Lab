# Football 1X2 predictor: what counts as a win (written before any model was run)

Written 2026-12-03, 23:00 UTC, before a single model was fitted. Lines below do not move afterwards.

## The claim under test

A model fed only with public football data gives better win/draw/loss probabilities than the
betting market's closing odds, and that turns into profit at Polymarket prices.

## Data and split

- Matches: the 11 top divisions on football-data.co.uk (England, Spain, Germany, Italy, France,
  Portugal, Netherlands, Belgium, Turkey, Scotland, Greece). Lower divisions may be used for
  training and ratings only.
- Every feature uses only what is public before kickoff. The decision time is **10 minutes before
  kickoff** (João, 2026-12-03), so the confirmed starting lineups may be used.
- Split by season, never at random:
  - ratings warm up from 2005/06;
  - train 2012/13 to 2022/23;
  - validation 2023/24: every choice (features, settings, blend weights) is made here;
  - **test 2024/25, 2025/26 and 2026/27 so far**, walk-forward: before each test season the model
    is refitted on all earlier seasons with the settings frozen on validation.
- Every model that is scored on the test seasons is listed in the results table, losers included.

## The baseline to beat

Closing odds turned into probabilities: Pinnacle closing where the file has it, otherwise the
market-average closing odds. The bookmaker margin is removed three ways (proportional, power,
Shin) and **the market gets whichever is best on the test seasons**.

## Lines

Primary measure: mean log loss on the test seasons (lower is better). Brier, ranked probability
score and accuracy are reported beside it. Differences come with a paired bootstrap 95% interval.

1. **Win (pure model):** a model that does not see any odds has lower test log loss than the
   closing odds, and the 95% interval of the difference excludes zero.
2. **Kill (pure model):** if the best pure model is more than 0.010 behind the closing odds, public
   fundamentals have no edge of their own at kickoff, and the model is only kept as an ingredient.
3. **Win (market plus model):** a model that also sees the odds beats the closing odds alone on
   test log loss, interval excluding zero. This is the test of whether the football data adds
   anything the market does not already know.
4. **Rounds:** round 1 ratings (Elo, Dixon-Coles), round 2 gradient boosting, round 3 neural net
   with team and player profiles, then blends. A later round "wins" over an earlier one only if
   its test log loss is lower with the interval excluding zero; otherwise the simpler one is kept.

## Profit and loss at Polymarket prices

- Entry: the Polymarket price of each outcome 10 minutes before kickoff (last price at or before
  that minute), plus 1 cent a share for crossing the spread, plus the taker fee that applied on
  that date. Sensitivity at 0 and 2 cents.
- Rule, fixed now: buy an outcome when model probability minus entry price exceeds a threshold;
  thresholds 0.02 and 0.05; flat $1 a bet. Quarter-Kelly staking is reported as a secondary view.
- Signals compared: the pure model, the market-plus-model blend, and the bookmaker closing odds
  alone (this last one asks whether Polymarket is simply less sharp than the bookmakers).
- **Win:** return on stake above zero on the test period with the 95% bootstrap interval excluding
  zero, on at least 300 bets. Fewer than 300 bets is reported as "not enough to say".
- The same rule is also run at bookmaker closing prices (Pinnacle, and best price across
  bookmakers) as a check that does not depend on Polymarket's short history.

## What is known going in

Published results put closing odds near 0.96 to 0.98 log loss on the big leagues and the best
public models roughly 0.01 to 0.03 behind. Beating line 1 would be a surprise. Lines 3 and the
Polymarket comparison are where an edge is more plausible.
