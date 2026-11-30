# The Ratchet

Mortal models, immortal library. Models are trained from scratch, used and deleted.
What improves is the library: a fixed-budget set of textbook programs, selected by
**teaching cost**, the training tokens a fresh student needs to pass a fixed held-out exam.

## Seed experiment

    pip install torch
    python seed_gap.py

Same student (3 layers, width 96, 0.34M parameters), same exam (1,000 held-out sums of
1-3 digit numbers), three textbooks. About 11 minutes on 4 CPU cores.

First run, 2026-11-30, 3 seeds, 6,000 steps, batch 64:

| Textbook | Reached 99% (pre-set bar) | Median tokens to 95% (post-hoc bar) | Final accuracy per seed |
|---|---|---|---|
| plain `123+456=579` | 0/3 | not reached in 3.71M | 0.856, 0.640, 0.912 |
| reverse `123+456=975` | 1/3 (1.48M tokens) | 1.42M | 0.984, 0.992, 0.972 |
| scratch (column by column) | 0/3 | 4.46M | 0.968, 0.972, 0.952 |

Honest reading: the ordering is clear, but the pre-set 99% bar was missed by 8 of 9 runs
and the 95% bar was chosen after seeing the data. The learning rate never decays, so
accuracy bounces between checks. Fix that before running any search.

## Rules every later experiment inherits

- The exam is fixed and held out by hash. It always asks the canonical prompt.
- A textbook may choose its notation, but the answer is read through a whitelisted
  decoder (identity or digit reversal), so the decoder can never do the arithmetic.
- Cost counts every training token. Report the median over seeds.
- Win and kill criteria are written down before the run.

## Next experiment: beat the textbook authors

An LLM proposes textbook programs, each scored by training fresh students.
- Win: at least 3x cheaper than the best human format, and at least 2x on a student
  never used in the search (4x the parameters, different depth).
- Kill: under 1.5x after about 300 evaluations, or the lead vanishes on the unseen student.
