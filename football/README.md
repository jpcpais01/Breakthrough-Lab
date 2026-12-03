# Football 1X2 predictor

Goal: win/draw/loss probabilities for European football that are good enough to find an edge
on Polymarket. The lines that decide win or kill are in [PREREG.md](PREREG.md), written before
any model ran. **No registered result exists yet**: see Status.

## Status (2026-12-03, 23:30 UTC)

Done
- Pre-registration, data fetcher, loader, leak-free features, ratings, walk-forward scoring,
  rounds 1 to 3 as code.
- Dry run on a GitHub mirror of the results (Bet365 pre-match odds standing in for the market,
  7,056 test matches, market 0.9634 log loss). **Not the registered test.**

  | model | test log loss | gap to that market |
  | --- | --- | --- |
  | Elo + ordered logit | 0.9803 | +0.017 |
  | online Dixon-Coles | 0.9791 | +0.016 |
  | boosting, no odds | 0.9753 | +0.012 |
  | odds recalibrated | 0.9628 | -0.001 |
  | boosting fed the odds | 0.9657 | +0.002 |

- Raw data downloaded on João's PC (`C:\Users\jpcpa\Documents\ClaudeGPUprojects\football\raw`):
  `fd` 440 season files with closing odds, `tm` 10 Transfermarkt tables (241 MB), `pm` 9,949
  Polymarket matches listed, price history download running. Understat (xG) is down for
  maintenance: 0 files.

Not done, in order
1. Get the raw data next to the code (see Data), then `python round1.py`. `data.load_fd` has only
   been exercised through the mirror adapter: check the season counts and the share of matches
   with `psc_h` (Pinnacle closing) and `avgc_h` per season first.
2. `python lineups.py`. **Never run on the real tables.** Check the table column names, the share
   of top-division matches since 2012/13 linked with both lineups (by division and season), that
   `lu_n_reg_missing_h` averages roughly 2 to 4, and one famous match by eye.
3. `python round2.py`, `python round3.py` (they pick up `lineup_features.parquet` and
   `xi_arrays.npz` when present).
4. Blends: stack model and market log-probabilities with a 3-way logistic regression, fitted on
   the earlier walk-forward seasons (`evaluate.STACK`, validation, earlier test seasons). The
   boosting model fed raw odds overfits; the small stack is the fair test of PREREG line 3.
5. Polymarket: match events to football-data matches (league code, kickoff time, team names via
   `pipeline.learn_name_map`-style voting), take the last price at or before kickoff minus 10
   minutes, then the profit-and-loss rule in PREREG. Taker fee for sports is
   shares x 0.05 x p x (1 - p); the date sports fees began is still to be found. Also compare
   Polymarket's price with the bookmaker close on log loss: if Polymarket is less sharp, that
   alone is an edge.
6. Injuries: `lineups.py` already counts squad players who are out and whose injury began after
   their last appearance (file `gh/player_injuries.csv`, to Oct 2025). Report with and without.
7. Write-up, paid-API recommendation for live use (API-Football Pro, $19 a month, looks like the
   fit: lineups, injuries and odds on every plan).

## Data (not in git)

Folder `$FB_DATA` (default `/home/claude/fbdata`) with `fd/ tm/ us/ pm/ gh/`.
`python fetch_data.py fd tm us --out $FB_DATA` needs open internet to football-data.co.uk, the
Transfermarkt bucket and Understat; the Polymarket steps are in the docstring. The copy of
`fetch_data.py` on João's PC has fixes to the Polymarket paging and market parsing that are
not in this branch yet: take that copy.
`gh/` comes straight from GitHub:
`raw.githubusercontent.com/salimt/football-datasets/main/datalake/transfermarkt/player_injuries/player_injuries.csv`.

## Files

| file | what |
| --- | --- |
| `data.py` | load season files, odds columns, three ways to remove the bookmaker margin |
| `ratings.py` | Elo, online Dixon-Coles (attack/defence on any count), score grid to 1X2 |
| `features.py` | pre-kickoff feature table (ratings, rolling form, rest, division context) |
| `lineups.py` | confirmed eleven, player values, regulars missing, rest, manager, injuries |
| `evaluate.py` | log loss, Brier, RPS, paired bootstrap, the walk-forward folds |
| `round1.py` `round2.py` `round3.py` | ratings, boosting, neural nets |
| `pipeline.py` | shared set-up, team-name matching between sources |
