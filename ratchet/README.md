# The Ratchet

Mortal models, immortal library. Models are trained from scratch, used and deleted.
What improves is the library: a set of textbook programs, selected by **teaching cost**,
the training tokens a fresh student needs to reach 99% on a fixed held-out exam.

Full write-up with the vision and the results: https://claude.ai/artifact/2tPkKQ7uUvDkBDWvA9NPxD

## Run it

    pip install torch
    cd ratchet
    python3 core.py runs/08_w6final.json out.jsonl 4    # the headline runs again, about a minute on 4 CPU cores
    python3 summ.py out.jsonl                           # the table

A job file is a list of `{task, book, seed, cap, lr, final, ...}`. One result line is appended per finished run.

## Layout

| Path | What |
|---|---|
| `core.py` | Student, training loop, exam, leak filter. One run = one fresh student on one textbook. |
| `tasks.py` | Arithmetic tasks and the registry. `world.py`, `world2.py`, `worldnl.py`: the invented worlds. |
| `books/<task>/*.py` | Textbooks. Each defines `lesson(task, rng, tokens)` and a whitelisted `DECODE`. |
| `evo_lib.py`, `evolve.py` | Lesson grammar and the automatic search over it. |
| `PREREG.md` | Tests whose pass and fail conditions were committed before they ran. |
| `runs/` | Every job file, result file and log of the night, including the failures. |
| `summ.py` | Summarises result files. |
| `seed_gap.py` | The first-night harness. Its exam split was flawed, see below. Kept for the record. |

## Rules every experiment inherits

- The exam is fixed and held out by hash. It always asks the canonical prompt.
- A textbook chooses its notation, but the answer is read through a whitelisted decoder
  (split on one marker, optional reversal), so the decoder can never do the work.
- Any lesson that shows a held-out conclusion is rejected by the harness, not by the textbook's good manners.
- Cost counts every training token. Medians over seeds, every run kept.
- The validation exam steers the search. A second, final exam is only used to confirm.
- Win and kill conditions are written down before the run.

## Results, night of 1 December 2026

Student: 3 layers, width 96. Cost = median training tokens to 99% on the validation exam.

### Knowledge that has to be combined (invented worlds)

| Test | Best textbook | Sentence baseline |
|---|---|---|
| World, 528 facts, 2 to 3 step conclusions | 0.28M (15 of 15 fresh runs, final exam 99.1 to 100%) | never: 0 of 17 runs up to 8M, three learning rates, two student sizes (98.8% at best, most near 90%) |
| Same, student with 4x parameters, never used in search | 0.20M (3 of 3) | never in 4M (90% at best) |
| Taxonomy, up to 4 steps, no search on it | 0.30M (3 of 3) with four principles, 3.0M with three | never in 6M (95% at best) |
| World with 4x the facts | 0.60M (3 of 3) | never in 8M (85% at best) |
| World with 16x the facts (8,448) | 2.4M (3 of 3, one run needed 6.2M) | not run |
| Questions in four English phrasings | 0.50M (3 of 3) | never in 6M (58% at best) |
| Both worlds in one student | 0.38M (3 of 3), against 0.25M + 0.25M apart | never in 6M (93% at best) |

Automatic search (`evolve.py`, no human or language model in the loop): starting from the sentence textbook, 15 generations
and 242 training runs over a grammar of 11 lesson types ended on `books/evo/g15_5.py`, which reaches 99% in 0.30M tokens
in 8 of 8 fresh runs (final exam 100%) and 0.20M on the bigger student. That equals the hand-built textbook. The grammar
contains the lesson types found by hand, so the search recombined them and did not invent them.

The four principles behind the best textbook:

1. Write the hidden steps down, in as few tokens as possible.
2. Every derivation walks the same path.
3. Teach each fact in the place it will be used: as a question cut off right after the fact. No fact sentences.
4. Cover every role a fact plays, including the middle of a derivation about someone else.

### Arithmetic

| Task | Best searched textbook | Best human format | Ratio |
|---|---|---|---|
| Addition, up to 3 digits, 8 fresh seeds | 0.85M | 1.30M (reversed answer) | 1.5x |
| Same, bigger unseen student | 0.60M | 1.20M | 2.0x |
| Addition, up to 5 digits, never seen by the search, 3 seeds | 1.30M (3 of 3) | 1 of 3 runs inside 6M | at least 4x, no bar set in advance |
| Multiplication, 3 by 2 digits, 6 fresh seeds | 3.9M (6 of 6) | 5.35M (4 of 6, worked steps) | 1.4x |
| Addition and multiplication in one student, 3 seeds | 3.3M (3 of 3) | 3.9M (3 of 3) | 1.2x, both below the sum of the skills apart |

The pre-set win bar was 3x on the 3-digit task, so arithmetic did not win.

### Things that did not work

- Curricula, emphasis on hard cases, drills and lookup tables: equal or worse everywhere.
- Longer, more careful worked solutions: worse than short ones.
- A small library: 25, 100 or 400 distinct worked questions peak at 16%, 68% and 94%.
- The first-night exam split depended only on the last digits of the operands, which hid ten of the hundred
  last-digit pairs from training. Those first-night numbers are withdrawn.

### Limits

Tiny students, invented worlds, templated language, and for most of the night the textbooks were proposed by hand.
The next step that matters is real text on a GPU.
