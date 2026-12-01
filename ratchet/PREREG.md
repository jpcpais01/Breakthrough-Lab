# Tests fixed before they were run

Written 2026-12-01 about 05:40 UTC, committed before any of these runs started.
The textbook under test in both is "every role" (principle 4): every base fact is shown in every
role it is used in, as the cut-off start of a derivation, with no fact sentences.
Student: 3 layers, width 96. Target: 99% on the validation exam, then checked on the final exam.

## A. Scaling: does the cost per fact stay flat as the world grows?

- Worlds: `world` (528 base facts), `world4` (2,112), `world16` (8,448). Same generator, 4 and 16 times as many
  people, towns and regions. Textbook: `books/world/g6_every_role.py`, unchanged.
- 3 seeds each. Caps: 3M, 8M and 24M training tokens.
- Measure: median training tokens to 99%, divided by the number of base facts.
- Win: tokens per fact at 4x and at 16x are each at most 2 times the value at 1x.
- Kill: more than 4 times at either size, or 99% not reached inside the cap in 2 of 3 runs.
- Baselines at 4x only (2 seeds, cap 8M): `chain` (sentences) and `g3_uniform30` (the best textbook before principle 4).
- Known risk: the student is tiny. If 16x fails, one rerun with the wider student (width 176, 4 layers) is allowed
  and will be labelled as a rerun.

## B. English questions: do the principles survive varied phrasing?

- Task `worldnl`: the same world, but every question kind has four English phrasings with the name at the start,
  the middle or the end. Each exam question is asked in one phrasing fixed by a hash.
- Textbooks, each written once with no search on this task: `books/worldnl/every_role.py` (principles),
  `books/worldnl/sent.py` (sentence baseline), `books/worldnl/uniform30.py` (best before principle 4).
- 3 seeds each, cap 6M.
- Win: `every_role` reaches 99% in 3 of 3 runs inside 2M tokens, and is at least 3 times cheaper than `sent`
  (or `sent` never reaches 99% in 6M).
- Kill: `every_role` misses 99% inside 2M tokens in 2 of 3 runs.
