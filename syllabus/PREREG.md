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

Written about 07:54 UTC, committed before the runs. Every run so far used learning rate 1e-3.

- The sentence textbook (`books/world/chain.py`) and the every-role textbook, each at learning rates 3e-4 and 3e-3,
  2 seeds each, cap 8M for sentences and 3M for every-role. The sentence textbook also on the wider student at 3e-4.
- If the sentence textbook reaches 99% at any of these settings, the headline comparison must use its best cost
  from any setting, and the page must say so.
- If the every-role textbook fails at either rate, the page must say the result is sensitive to the learning rate.

## F. Real text: does "teach each fact where it is used" beat the original prose?

Written 2026-12-01 and committed at 17:57 UTC (commit 15f9fd8), before any real run. (This line first said
"about 18:40 UTC", which was a wrong guess at the clock; the commit time is the record.) Only a 60k-token crash test of each textbook and a
speed benchmark were run before this was written; every crash-test exam scored 0%.

**Corpus.** 2WikiMultihopQA, dev split (real Wikipedia paragraphs, two-step questions, the two base facts given as
triples with the sentence that states each). `real/build.py` keeps 6,259 questions over 132 relation pairs after
filters that never look at a model (`real/data_stats.json`). 5,029 are teachable, 608 are the validation exam and
622 the final exam. The split is by the first article, so a held-out subject never appears in any worked question,
and a held-out conclusion (subject together with answer) is not readable from any single training text of any textbook.
Example: "Who is the mother of the director of film X?", facts X -director-> Y and Y -mother-> Z, answer Z.

**Student.** Fresh, 6 layers, width 384, 8 heads: 36.4M parameters (10.7M in the layers, the rest is the 33k-token
vocabulary). The CPU student had about 0.4M, so this is over 25 times larger in the layers and 80 times in total.
GPT-2 sub-word tokens. AdamW, learning rate 3e-4 after 300 warm-up steps, batches of 2,048 tokens for every textbook.

**Textbooks**, each written once, no search (`real/train.py`):
- `role`: the winning format. No prose. Each first fact as its question cut off right after the fact, each second fact
  in the middle of a derivation about "someone", and the teachable questions worked as `Q -> Y <ans> Z`.
- `prose_sent`: the original Wikipedia sentence for each fact under its article title, plus the same worked questions.
- `prose_par`: the original Wikipedia paragraphs under their titles, plus the same worked questions.
- `prose_quote`: the original sentences, and worked questions answered by reciting both sentences before the answer.
  This is the "chain of sentences" baseline of the invented worlds and the strongest use of prose I know.
Every textbook is half fact lessons and half worked questions, sampled at random.

**Measure.** Training tokens until 99% exact-match on the validation exam (checked on 250 questions, confirmed on all
608), exam sat every 25% more tokens from 250k. Median over seeds. Then the final exam once.
`role` runs 3 seeds with a cap of 30M tokens. Each prose textbook runs 2 seeds with a cap of 10 times the median cost
of `role`, but never under 10M or over 60M (30M if `role` never gets there).

- **Win:** `role` reaches 99% in 3 of 3 runs inside 30M with 98% or more on the final exam, and its median cost is at
  least 3 times lower than the median of every prose textbook. A prose run that never reaches 99% counts as its cap.
- **Kill:** `role` misses 99% inside 30M in 2 of 3 runs, or any prose textbook has a median cost within 1.5 times
  that of `role`.
- Anything in between is an advantage that did not win, and is reported as that.
- If `role` stalls between 95% and 99%, that is a kill by the letter. Tokens to 90% and 95% and the best accuracy of
  every textbook are reported either way, as secondary numbers that do not decide the verdict.

**Fairness check on the learning rate.** `role` and the prose textbook with the highest best accuracy are each rerun
at 1e-4 and 1e-3, one seed, same caps. If prose reaches 99% at any setting, the headline uses its best cost.

**Known limits, stated up front.**
- The rewrite into the `role` format uses the dataset's own triples, so it is a perfect rewrite. A language model
  doing the rewrite on raw text would make mistakes this test does not see.
- The questions are template-generated (that is how 2WikiMultihopQA was built). The prose is real.
- As in the invented worlds, `role` shows the wording of each exam question during training, cut off after the first
  fact. It never shows the answer with the subject. The prose textbooks do not see exam questions at all.
- Reported for every exam: accuracy split by whether the second fact also appears in a worked training question
  (385 of the 1,230 held-out questions) or is only taught as a fact.
- A fresh student that has only ever read this small corpus cannot be expected to understand English. Failing to pull
  facts out of memorised prose is a known effect (Allen-Zhu and Li, 2023, "Physics of language models 3.1"). If prose
  loses, that is the expected direction; the open question is the size of the gap on real text, and whether reciting
  the prose closes it.

## G. Real text, second attempt: a real "someone else"

Written 2026-12-01 about 18:45 UTC, after test F failed and before any run of this one.

**What F showed.** `role` missed the bar in 3 of 3 runs: 39 to 41% on the validation exam, 37 to 43% on the final
exam, flat from about 6M tokens to the 30M cap, with the training loss near zero. That is a kill by the rule in F.
Split of the held-out answers: right in about 3 of 4 cases when the second fact also appears in a worked question
about another real subject, right in about 1 of 4 when it was only taught in the lesson about "someone". The first
step was right in about 2 of 3 cases. In the corpus, 3,514 of 4,082 second facts are used by exactly one worked
question. In the invented worlds every town was shared by about five people, so the student had to learn the second
step as something that does not depend on the subject. Here it can memorise each worked answer under its subject,
and the "someone" lesson does not carry over to a real name.

**Change, made once, no search** (`role_v2` in `real/train.py`):
1. The second fact is shown in the middle of a derivation about a real other subject: the question of a random
   teachable question with the same two relations, then the middle entity, then marker and answer. Only the marker
   and the answer are scored. The borrowed question is not true of that subject and is never scored.
2. The first-fact lesson is cut off after the answer marker instead of before it, so the student is taught where the
   first step ends for every question.
The leak rule is unchanged and checked at lesson time: no lesson may contain a held-out subject together with its answer.

**Runs.** Same student, exam, learning rate and batch as F. 3 seeds, cap 30M tokens.
- **Win:** 99% on the validation exam in 3 of 3 runs inside 30M, 98% or more on the final exam, and a median cost at
  most a third of every prose textbook of F (a prose run that never reached 99% counts as its 30M cap).
- **Kill:** 99% missed in 2 of 3 runs.
- In between: reported as partial, with tokens to 90% and 95% and the split by kind of second fact.

**What this can and cannot show.** This is a second attempt, designed after looking at F's validation answers and at
the aggregate final-exam numbers of F. A win here is weaker evidence than a win in F would have been, and needs a
fresh corpus (the 167k-question train split of the same dataset has never been touched) before it counts as a result.

**Results of F and G** (added after the runs, 2026-12-01 about 22:00 UTC). F: `role` reached 99% in 0 of 3 runs, final
exam 41%, 43%, 37%: kill. G: `role_v2` reached 99% in 0 of 3 runs, final exam 95%, 93%, 92%: kill by the rule, with
the gain reported as partial. Prose textbooks, 1 seed each instead of the planned 2: final exam 3.7% (`prose_sent`),
2.6% (`prose_par`), 1.3% (`prose_quote`). Learning-rate check: `prose_sent` 3.4% and 3.1%, `role` 42.9% and 40.5% at
1e-3 and 1e-4. Tables and deviations are in `README.md`.
