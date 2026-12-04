# Football 1X2 predictor

Goal: win/draw/loss probabilities for European football that are good enough to find an edge
on Polymarket. The lines that decide win or kill are in [PREREG.md](PREREG.md), written before
any model ran.

## Result (2026-12-04): no edge. Kill line hit.

Test: 8,176 top-division matches, 2024/25 to 2 Dec 2026, walk-forward. Baseline: closing odds
(Pinnacle, else the market-average close; power de-vig), log loss **0.9578**.

| pre-registered line | result | verdict |
| --- | --- | --- |
| 1. A model with no odds beats the closing odds | best pure model 0.9689, +0.0111 behind [+0.0078, +0.0143] | not met |
| 2. Kill if the best pure model is more than 0.010 behind | +0.0111 (the model picked on validation: +0.0117) | **kill** |
| 3. Odds plus model beat the odds alone | stack 0.9578, -0.0001 [-0.0010, +0.0008]; against recalibrated odds +0.0005 worse | not met |
| Polymarket profit, 10 minutes before kickoff, 300+ bets | pure model -8.1% [-13.9%, -2.2%] on 2,699 bets | not met |

What the run found:

- **Polymarket is as sharp as the bookmakers' closing line.** On 4,344 matches its price 10 minutes
  before kickoff scores 0.9568 against 0.9571 for the closing odds (-0.0002 [-0.0011, +0.0006]).
  It reaches the closing line about 60 minutes before kickoff, in every league and in the
  thinnest quarter of matches by money traded. Second divisions too (3,015 matches).
- **Lineups are the largest gain any round produced** (-0.0047 [-0.0067, -0.0026]; -0.0063 on
  matches with a lineup), about a third of the model's gap to the odds. The market prices the
  same news 75 to 45 minutes before kickoff. The 10% biggest lineup surprises move the Polymarket
  price 1.7 cents; a trade at even odds costs about 2.25.
- **Round against round:** boosting beats the ratings (-0.0043 [-0.0072, -0.0014]). Player form,
  the neural nets and the blends do not beat boosting + lineups, so by line 4 the simpler model
  stays. The profile net overfits (+0.0095 worse).
- Of 78 profit-and-loss cells, one has an interval above zero (the stack at zero spread and old
  fees, +9.2% on 648 bets). It uses closing odds 10 minutes newer than its entry price, and with
  today's fee the same cell is -0.1%. Not counted.

- Costs did not kill it: with no spread and no fee at all the pure model still returns -5.0%
  [-9.8%, +0.2%] on 4,111 bets. Live books on 2026-12-04 (240 football markets): 1 cent between best
  bid and best ask, fee rate 0.05 on every one (`results/pm_census.json`).

Full table: [results/table.md](results/table.md). Profit and loss: `results/pnl.json`.
Exploratory checks (not registered, run after the results were in): `results/explore.json`.
Run logs: `results/logs/`. Write-up with the paid-API recommendation:
https://claude.ai/artifact/FUGrbxNtU3mDEuuzTEGmTU

Recommendation: stop the match-result predictor as a Polymarket edge and do not buy a data feed
for it. The test seasons have now been seen: a new football claim needs fresh matches.

## Rerun

Under an hour on 4 CPUs, downloads included. Data first (see Data), then from `football/`:

    export FB_DATA=/home/claude/fbdata
    python lineups.py && python lineups.py --v2
    python round1.py && python round2.py && python round2.py --v2
    python round3.py && python round3.py --v2
    python polymarket.py && python blend.py && python table.py && python pnl.py && python explore.py

Needs `lightgbm`, `torch` (CPU build is enough), `pandas`, `pyarrow`, `scipy`.

## Data (not in git)

Folder `$FB_DATA` (default `/home/claude/fbdata`) with `fd/ tm/ us/ pm/ gh/`. Needs open internet
to football-data.co.uk, the Transfermarkt bucket, `gamma-api.polymarket.com`,
`clob.polymarket.com` and `raw.githubusercontent.com`.

    python fetch_data.py fd tm us --out $FB_DATA
    mkdir -p $FB_DATA/gh && curl -sL -o $FB_DATA/gh/player_injuries.csv https://raw.githubusercontent.com/salimt/football-datasets/main/datalake/transfermarkt/player_injuries/player_injuries.csv
    python fetch_data.py pm_sports --out $FB_DATA
    python fetch_data.py pm_events --out $FB_DATA --pm-sports epl,lal,bun,sea,fl1,por,ere,bel1,tur,scop,gre1,elc,el1,el2,enl,bl2,itsb,es2,fr2
    python fetch_data.py pm_prices --out $FB_DATA

- `fd`: 452 season files in about 10 minutes. `tm`: 10 tables, 241 MB, under a minute.
  `us` (Understat, xG) returned an error page: 0 files, so no model here uses xG.
- `pm_prices` writes one line per market to `pm/prices.jsonl`: `side` (home, draw, away), `kickoff`
  (UTC epoch seconds), `history` (10-minute bars from 48 h before kickoff) and `history_fine`
  (1-minute bars over the last 2 h). Resumable. The default of 7 requests a second (`PM_RATE`) is
  slow; 25 a second with 14 workers ran 22,518 markets with no failures.

Coverage limits that shape the results:

- Pinnacle closing odds end partway through 2025/26; after that the baseline is the market-average
  close (level with the registered baseline on the matches that have both).
- The Transfermarkt tables stop in July 2026: no lineups for 2026/27.
- Polymarket: the Premier League from August 2024, the other leagues from 2025/26. Sports fee
  rates stored on the markets: 0 until March 2026, 0.03 in April and May 2026, 0.05 from August 2026.
- 37 matches are left out of the Polymarket test because Polymarket's kickoff and football-data's
  disagree by more than 5 minutes.

## Files

| file | what |
| --- | --- |
| `PREREG.md` | the win and kill lines, written before any model ran |
| `fetch_data.py` | downloads: football-data, Transfermarkt, Understat, Polymarket events and prices |
| `data.py` | load season files, odds columns, three ways to remove the bookmaker margin |
| `ratings.py` | Elo, online Dixon-Coles (attack/defence on any count), score grid to 1X2 |
| `features.py` | pre-kickoff feature table (ratings, rolling form, rest, division context) |
| `lineups.py` | confirmed eleven, player values, regulars missing, rest, manager, injuries; `--v2` adds player form and values by position |
| `evaluate.py` | log loss, Brier, RPS, paired bootstrap, the walk-forward folds |
| `pipeline.py` | shared set-up, team-name matching between sources |
| `round1.py` `round2.py` `round3.py` | ratings, boosting (with the odds-start variant), neural nets; `--v2` runs the 2b and 3b variants |
| `blend.py` | log-linear pools fitted walk-forward: pure blends, recalibrated odds, the odds + model stack |
| `table.py` | the registered table from the saved predictions, round-against-round intervals |
| `polymarket.py` | Polymarket match table: prices at fixed minutes before kickoff, fees, link to football-data |
| `pnl.py` | the fixed betting rule at Polymarket and bookmaker prices |
| `explore.py` | exploratory: sharpness by league, money and time, calibration, lineup news, long shots |
| `pm_census.py` | exploratory: live football order books (spread, cost of buying $100), money and fee rate by Polymarket category |
