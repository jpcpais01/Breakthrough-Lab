# Galileo: pre-registration of the first test

Written 2026-12-06, 03:15 UTC, and committed before any model was trained.
No line below may move after the first run. Tiny CPU runs made while
building the code are shape tests of the scripts, not results.

## What is claimed

A transformer trained from scratch on a formal physics language, with no
natural language, can do two things with physics it never trained on:

1. **Use an unseen law.** Given a law it never saw, written out as
   equations, find an object that satisfies it (task SOLVE).
2. **Find an unseen law.** Given two objects, write the law that links
   them, for textbook laws whose shape was kept out of training (task LINK,
   João's bridge finder).

If neither holds, the model only replays its generators and the idea is
dropped.

## What is held out (fixed now)

Laws, for test 1:

| Law | Tier | Why |
|---|---|---|
| `mechanics.damped_oscillator` | near | friction and spring both seen, never together |
| `waves.klein_gordon` | near | wave operator and mass term seen apart |
| `relativity.relativistic_force` | far | relativistic momentum: a structure no training law has |
| `quantum.ground_state` | far | Schrödinger's equation is trained with the potential unknown; here the state and energy are unknown |

Links, for test 2 (15 textbook laws, kept out by shape, meaning the law with
parameters, numbers and coordinates blanked, in both directions):

- near: momentum, Newton's second law, field from potential, charge density from potential
- far: kinetic energy, Lorentz factor, Schrödinger potential, Riccati partner potential, energy from partition function, oscillator force
- long: relativistic momentum, relativistic kinetic energy, relativistic force, damped oscillator force, oscillator energy

## Arms

Same model, same minutes, same card, one seed each. Model: 6 + 6 layers,
width 512, 8 heads (about 44M weights). Budget: 30 minutes of training per
arm on one RTX 5090. Data is generated fresh during training.

| Arm | Trained on |
|---|---|
| `full` | the 43 other laws (60%) and random bridges (40%), with every held-out law and link shape removed |
| `ceiling` | the same plus the held-out laws and links |
| `single:mechanics`, `single:waves`, `single:relativity`, `single:quantum` | that one domain's laws minus its held-out law |
| `random` | random differential operators, no physics (the sceptic's arm) |

## Measure

Every test problem is new and its reference answer has passed the checker.
The model proposes 10 candidates by beam search. A problem is solved if any
candidate passes the checker (`galileo/check.py`), which never looks at the
reference. Solve rate at 1 candidate is reported beside it.

- Test 1: 300 problems per held-out law.
- Test 2: 200 problems per held-out link.

## Lines

**Test 1, unseen laws (arm `full`):**

| Quantity | Win | Kill |
|---|---|---|
| near tier, mean solve rate | 50% or more | under 15% |
| far tier, mean solve rate | 20% or more | under 1% |
| transfer: `full` minus the single-domain arm, mean over the 4 laws | +15 points or more | under +5 points |

- Near kill or transfer kill: the "one model across physics" claim is dead.
- Far kill: the model cannot start on new structure from nothing. A far
  solve rate above 1% matters because verified solutions can be fed back as
  training data (stage B); below 1% there is nothing to feed back.
- Sceptic's arm: if `random` is within 5 points of `full` on the held-out
  laws, physics content is not what makes the model general, and the design
  changes to training on the widest spread of laws. This is a redesign, not
  a kill.

**Test 2, unseen bridges (arm `full`), against brute force:**

Brute force is the baseline that needs no learning: list right-hand sides
`g` for `F1 = g` and `F0 = g`, shortest first, over the other object, its
first and second derivative, the parameters in the problem, the numbers 1
and 2, and the operators + − × ÷, square, square root, reciprocal and
minus, dropping duplicates that agree at 4 test points. It gets 10 seconds
of one CPU core per problem, and every hit is confirmed by the checker.

| Quantity | Win | Kill |
|---|---|---|
| near tier, model solve rate | 50% or more | under 15% |
| long tier, model solve rate | 20% or more, and above brute force | under 2% |

- Long kill: brute force is at least as good everywhere it reaches and the
  model adds nothing beyond it. The bridge finder as a learned model is dead
  (brute force stays as a tool).
- The far tier is reported, with no line: brute force is expected to solve
  most of it, and the comparison there is cost.

## Brute force, measured before any model (cloud CPU, 2026-12-06 03:47 UTC)

First 50 problems of each held-out link, 10 s each (`results/brute.json`):
near 98%, far 97%, long 5% (rel_momentum 6%, rel_kinetic 0%, rel_force 2%,
damped_force 8%, oscillator_energy 8%). So brute force owns the near and far
bridges; the model has to earn its place on the long ones.

## Rules

- **Void, not kill:** if `ceiling` solves under 50% of the held-out law
  problems (mean of the 4), 30 minutes was too little to learn these laws
  even when trained on them. The test is void and is rerun once at 60
  minutes per arm.
- **At the line:** a result within 5 points of a line is repeated with two
  more seeds before a verdict. For the 1% and 2% kill lines, "at the line"
  means between half and twice the line.
- Results are reported against cost (minutes and dollars on the card, fresh
  and repeated training examples), per João's rule of 2026-12-02.
- Every arm's log and result file is committed, including failures.

## Known weaknesses, stated in advance

- Objects are drawn first and pushed through the law, so the given part of
  a law often contains pieces of the answer. A model can learn to read the
  answer off those pieces. Lample and Charton (2019) found models trained
  this way do badly on problems generated the other way round. The test
  problems here are generated the same way as training, so this test does
  not measure that weakness.
- Held-out links are excluded by shape. A law with one extra constant is a
  different shape and may appear in training. That is why the near tier is
  called near.
- Laws are in natural units. A separate units checker would add nothing
  here: with the law in the prompt, an answer with wrong units cannot pass
  the plug-in check.
- One seed per arm.

## Amendment 1 (2026-12-06, night; written before any test run)

João asked for the night to be used to make the pod run better. Every
decision below was made on a **development split** (dev laws
`waves.telegraph`, `heat.fisher`, `fluids.burgers`,
`statmech.partition_from_energy` and six dev bridges), which the dev arms
leave out and the test arms train on as before. No model has been scored on a
test law or a test link. The lines above are unchanged; this adds to them.

**Fixes to the generators**
- Three training laws whose answer is a constant (`mechanics.spring_constant`,
  `heat.diffusivity`, `waves.wave_speed`). Before them the token `C0` and a
  constant answer appeared only in the held-out `quantum.ground_state`, which
  would have tested the format rather than physics. Training laws: 43 → 46.
- Multiplying out no longer splits logarithms or powers. It had produced
  sources that disagree with the law at the checker's complex points (about
  2% of one law's problems).
- Test sets hold no repeated problem. About 8% of fresh draws of a law repeat
  one of its 150 test problems, so the old sets over-weighted the most common
  small answers. The held-out test sets are therefore new draws, and the
  brute-force baselines were rerun on them (fingerprints in `results/`).

**Test 3, stage B (new).** From the `full` checkpoint, 8 rounds of
self-training on the 4 held-out laws: pose 400 fresh problems per law per
round (their reference answers are thrown away; any posed problem that equals
a test problem is skipped), propose 8 beam and 16 sampled answers each, keep
what the checker accepts, train 1.5 minutes on those mixed half and half with
the ordinary training stream. Control: the same rounds and minutes with
ordinary training only (`--share 0`). Measured on the same 300 test problems
per law, solve@10, mean over the 4 laws.

| Quantity | Win | Kill |
|---|---|---|
| gain from round 0 to round 8 | +15 points or more, and at least +10 more than the control | under +5 points, or under +5 more than the control |

Dev evidence that set these numbers (3.2M weights, CPU, `results/dev/`):
6 rounds took the 4 dev laws from 14% to 39% (Burgers 17 → 53%, Fisher
9 → 51%, telegraph 27 → 35%, partition 3 → 17%); the control stayed at 13%
over 4 rounds. A first run (`SB1_selftrain_contaminated.log`, 15% → 46%) is
kept but not counted: its bank could include test problems. On top of the
random-operator model (E3, see below) the same 6 rounds took the dev laws
from 47% to 67% (Fisher 59 → 81%, Burgers 65 → 75%, partition 11 → 61%,
telegraph 55 → 49%), so the two gains add up. Brute force solves 53% of the
same dev laws in 10 s per problem.

**Brute force for SOLVE (new, reported with no line).** `brute_solve.py`
enumerates answers smallest first with exact derivatives and confirms hits
with the checker, 10 s per problem, on the first 50 test problems of each
held-out law. The report shows it beside the model on the same problems.

**Random operators in every physics arm (new).** `full`, `ceiling` and the
single-domain arms now give half of their training stream to random
differential operators (the generator of the `random` arm); the physics
shares shrink to fit. On dev this was the largest gain found. Same model, 60
CPU minutes, unseen dev laws solved in 10 tries: 14% with no random
operators (E1), 47% with 30% (E3: telegraph 55%, Fisher 57%, Burgers 65%,
partition 11%) and 59% with 50% (E4: telegraph 62%, Fisher 88%, Burgers 69%,
partition 16%). At 70% (E5) the laws reached 61%, no better within noise,
while the dev bridges fell (power 79 → 28%), so 50% it is. Between 30% and
50% the dev bridges barely moved. A 30% run made before
the leak guard below (E2) gave 49%, so the gain did not come from the leak.
- Leak guard: a random operator can be a held-out law by chance (1.5% of
  random draws had the operator of the damped oscillator). The operator
  signature of every test and dev law (the set of its terms in the unknown,
  coordinates renamed) is now refused by the random generator.
- `full-norandom`, the `full` arm as first registered, runs last as an
  ablation with no line.
- Transfer is now `full` minus a single-domain arm that also has random
  operators, so it measures what breadth of physics adds beyond random
  operators. This makes the transfer line harder to pass; the lines stay.
- The sceptic's line is unchanged: if `random` alone comes within 5 points
  of `full`, physics content is not what generalises.

**Training bridges of up to 6 operations (new), and far and long links held
out by skeleton.** Random training bridges were drawn with up to 4
operations; now up to 6. On dev (E3 against E2, same minutes) the long dev
bridges went from 1% to 7% (tanh velocity 1 → 13%, curvature 1 → 0%), the far
ones from 54% to 58%, and the near one from 28% to 19% (100 problems each).
Long bridges are where brute force fails, so 6 it is. Longer random bridges
come closer to the held-out laws, so far and long links are now also held out
by **skeleton**: the shape with signs, parameters and numbers dropped, in
both directions. In 6,000 draws no training bridge had the skeleton of a long
link before this rule; 0.4% had one of a far link (mostly `B = A'/A` next to
`B = -A'/A`). Near links stay held out by shape, as registered: their
skeletons are `B = A'` and `B = A''`, which training needs.

**Test 4, cracking a long law (new).** When many pairs share one hidden law,
a solver only has to crack one pair with the general law; the law then
solves every other pair. On dev, self-training on the two long dev bridges
showed exactly this: two rounds took curvature from 0% to 98% and tanh
velocity from 13% to 100% (`SB4`), because one round found the law on 2% and
12% of the posed pairs. Brute force can do the same, so the fair test gives
it the same reuse (`reuse.py`): each solver gets 50 fresh pairs of a family
(never test pairs), keeps every law the checker accepts on its own pair, and
scores the share of the 200 test pairs that a kept law (or its mirror image)
solves. A family counts as cracked when that share is 50% or more. Solvers:
brute force at 10 s per pair, and the `full` model with 8 beams and 16
samples per pair and no training. On dev, brute force cracked tanh velocity
and the Wronskian (90% and 96% of pairs) but not curvature (0 of 50 pairs);
the model cracked all three, curvature from 1 pair of 50.

| Quantity (5 long test links) | Win | Kill |
|---|---|---|
| families the model cracks and brute force does not | 2 or more | none |

**Brute force for SOLVE, measured (cloud CPU, 08:18 UTC, `results/brute_solve.json`).**
First 50 test problems of each held-out law, 10 s each: damped oscillator
56%, Klein-Gordon 36%, relativistic force 80%, ground state 36% (dev laws
42 to 60%). This is a strong yardstick. The report prints it beside the
model on the same 50 problems, with the model's time per problem.

**Bridge brute force, rerun on the new test sets (09:43 UTC, `results/brute.json`).**
Same search, same budget: near 98%, far 96%, long 4.4% (relativistic
momentum 4%, relativistic kinetic energy 0%, relativistic force 2%, damped
force 8%, oscillator energy 8%). The old numbers (98, 97, 5) stand above as
written (`results/brute_before_amendment1.json`); the report uses the new
file, whose fingerprints match the new test sets.

**Pod order:** smoke test, `full`, stage B, stage B control, test 4,
`ceiling`, the four single-domain arms, `random`, `full-norandom`, then the
bridge tool on seven textbook pairs. About 5.5 hours.
