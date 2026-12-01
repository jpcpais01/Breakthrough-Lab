# Tests fixed before they were run

Written 2026-12-01 about 05:22 UTC, committed before any of these runs started.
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

## C. Automatic search: can a blind loop find the textbook without me?

Written about 05:26 UTC, committed before the search started. Until now I proposed every candidate by hand.

- Search space: `evo_lib.py`, a grammar of 11 lesson types and 2 switches. It contains the lesson types I found by
  hand tonight, so this tests whether a blind search can assemble them, and whether it finds something better.
  It cannot invent a lesson type outside the grammar.
- Search: `evolve.py`. Starts from the human sentence textbook only. 4 survivors, 8 children per generation,
  15 generations, 2 seeds per child, about 240 training runs. Fitness is training tokens to 99% on the validation exam.
- Afterwards the top survivor is rerun on 8 fresh seeds with the final exam, and on the wider student.
- Win: the top survivor reaches 99% in at least 7 of 8 fresh runs inside 1M tokens, with 99% or more on the final exam
  (the human start never reaches 99% in 8M).
- Strong win: its median cost is at or below the hand-designed `g6_every_role` (0.30M at the same 100k check spacing).
- Kill: the top survivor fails 99% inside 2M tokens on more than half of the fresh runs.

## D. Two chapters in one student: do the costs add, or interfere?

Written about 05:38 UTC, committed before the runs.

- Task `world+taxo`: one student must pass a mixed exam on both invented worlds (the two share 88 names by accident,
  which stay in as homonyms).
- Textbook `books/joint/both.py`: the two every-role textbooks, half and half, unchanged. Baseline `books/joint/sent.py`.
- 3 seeds each, cap 3M (baseline cap 6M, 2 seeds), checks every 25k tokens. The taxonomy textbook alone is rerun with
  the same 25k spacing so the comparison is like for like.
- Win: the joint median is at most the sum of the two separate medians (teaching composes without interference).
- Kill: the joint median is over 1.5 times that sum, or 99% is missed inside 3M in 2 of 3 runs.

## E. Fairness check: was the sentence baseline held back by my training settings?

Written about 07:58 UTC, committed before the runs. Every run so far used learning rate 1e-3.

- The sentence textbook (`books/world/chain.py`) and the every-role textbook, each at learning rates 3e-4 and 3e-3,
  2 seeds each, cap 8M for sentences and 3M for every-role. The sentence textbook also on the wider student at 3e-4.
- If the sentence textbook reaches 99% at any of these settings, the headline comparison must use its best cost
  from any setting, and the page must say so.
- If the every-role textbook fails at either rate, the page must say the result is sensitive to the learning rate.
