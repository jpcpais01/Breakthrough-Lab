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
