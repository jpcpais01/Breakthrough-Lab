# Galileo: a physics model that speaks only equations

A transformer trained from scratch on a formal physics language. No natural
language anywhere: a problem goes in as equations, an answer comes out as an
expression or a law, and a checker decides whether it is right by plugging it
in. Started 2026-12-06 from João's idea in the project chat.

**Status:** code built and tested on the cloud CPU; the night of 6 December
was spent tuning it on a development split (`results/dev/`). The
pre-registered test (`PREREG.md`, with Amendment 1) is ready for one RTX 5090
pod. No model has been trained at full size and no test law has been scored.

## The two tasks

| Task | In | Out | Example |
|---|---|---|---|
| SOLVE | a law, with its source filled in | an object that obeys it | `x'' + 2b x' + w²x = f(t)`, start values → `x(t)` |
| LINK (João's bridge finder) | two objects | the law that links them | `A = cos(wt)`, `B = −m w sin(wt)` → `B = m A'` |

The two are mirror images: LINK writes laws in exactly the syntax SOLVE
reads. A bridge only counts if it never mentions a coordinate except to
differentiate by it (otherwise `B = A · (B/A)` always works), and it must
break when either object is swapped for a random one (no tautologies, no laws
about one object alone). Among valid bridges, shorter is better.

## How it works

- **One language** (`lang.py`): prefix notation over 87 tokens: numbers,
  14 parameters, 8 coordinates, operators, `D` (derivative), `AT` (value at a
  point) and `EQ`.
- **One checker** (`check.py`): plug the answer into every equation and test
  whether the residual is zero at random complex points, at three precisions
  (true zero shrinks with precision, a real value does not). It never looks
  at the reference answer, so any valid answer passes, including ones no
  generator made.
- **50 laws in 11 domains** (`laws.py`): mechanics, gravity,
  electromagnetism, waves, heat, quantum, thermodynamics, statistical
  mechanics, fluids, optics, relativity. Generated backwards with no solver:
  draw the answer, push it through the law (only differentiation), hand the
  model the result. The law is in the prompt, so a law never trained on can
  still be asked.
- **Bridges** (`links.py`): random laws `B = g(A, A', A'', constants)`, plus
  pairs linked by identities such as `A² + B² = 1`. Fifteen textbook laws
  are held out by shape (momentum, Newton's second law, Lorentz factor,
  Schrödinger's potential, relativistic momentum and others).
- **Random operators** (`laws.random_law`): 30% of training is random
  differential operators with no physics in them. On the dev split this
  more than tripled the solve rate on unseen laws (14% → 49%): the model
  learns to read an operator instead of recognising a law. A guard refuses
  any random operator with the same terms as a held-out law.
- **Model** (`model.py`): plain encoder-decoder transformer, 6 + 6 layers,
  width 512 (44M weights), beam search with a key-value cache.
- **Self-training** (`selftrain.py`, stage B): the model poses fresh
  problems of a law it never saw, proposes answers, keeps the ones the
  checker accepts and trains on them. No reference answer is used. On dev
  it took the unseen laws from 14% to 39% in 6 rounds while a control with
  the same minutes of ordinary training stayed flat.
- **Data** (`data.py`): generated fresh during training by worker processes;
  when they fall behind, recent problems are repeated, and the share of each
  is logged.
- **Brute force** (`brute.py`, `brute_solve.py`): the baselines that need no
  learning: enumerate laws (or answers, with exact derivatives) smallest
  first for 10 seconds per problem, and confirm hits with the checker.

## The bridge finder as a tool

```
python -m galileo.bridge "cos(w*t)" "-m*w*sin(w*t)"
A(t) = cos(t*w)
B(t) = -m*w*sin(t*w)
  B = A'*m          7 tokens   brute force + model
```

Type A and B in Python syntax with one coordinate (`x y z t r T V be`) and
parameters from `a b c g h k m q w A E G L nu`. The trained model proposes
laws (beam search plus 100 samples), brute force searches small laws for 5
seconds, and only laws that pass the checker are printed, shortest first.
On the pod it uses the `ceiling` model, which has seen every law.

## Cracking a hidden law (Test 4)

When many pairs share one hidden law, a solver only needs one pair cracked
with the general law; the law then solves the rest. `reuse.py` gives the
model and brute force the same 50 fresh pairs and the same reuse. On dev,
brute force could not crack the curvature law in 50 pairs at 10 s each; the
model found it from 1 pair, and that law solved all 100 test pairs.

## The test (PREREG.md, fixed before any training)

Four laws and fifteen links are held out. Eight arms of 30 minutes each on
one 5090: `full` (everything else), `ceiling` (nothing held out), four
single-domain arms, `random` (random operators, no physics, the sceptic's
arm) and `full-norandom` (ablation). Then stage B: the `full` model
teaches itself the four held-out laws, against a control; and Test 4 on the
five long held-out bridges. Win and kill lines are in `PREREG.md`;
`report.py` applies them.

## Running it

On a GPU pod (about 5.5 hours for everything; finished steps are skipped on
restart):

```
cd /workspace && (git clone -b claude/project-thread-v8vopq https://github.com/jpcpais01/Breakthrough-Lab galileo-lab || git -C galileo-lab pull) && cd galileo-lab && (setsid nohup bash galileo/pod/run.sh > /dev/null 2>&1 &)
```

Status and verdict at any time:

```
cd /workspace/galileo-lab && python -m galileo.report
```

Locally: `python -m galileo.tests.test_all` (about a minute),
`python -m galileo.train --arm full --minutes 30 --out galileo/runs/full`,
`python -m galileo.brute --out galileo/results/brute.json`.

## Prior art (checked 2026-12-06)

- Lample and Charton 2019 (symbolic integration, backward generation):
  the generator trick used here. Known weakness: models trained on
  backward-generated problems do badly on forward-generated ones.
- Alfarano, Charton and Hayat 2024 (Lyapunov functions): a symbolic
  transformer found new results in an open problem; the closest proof that
  this kind of model can discover.
- FoundPDE (2610.26963): one transformer across PDE families, but
  data-to-equation, and unseen families need an adaptation step.
- SymPlex (2602.03816): RL for symbolic PDE solutions, one equation at a time.
- AI-Newton (PRR 2026), AI Feynman, PySR, AI Poincaré: discovery of laws
  from data. Galileo's bridges start from exact objects, not data.
- Albert (2603.28935): from-scratch transformer on a formal language for
  particle physics theories.

Not found: one from-scratch model across all of physics, conditioned on the
law, tested on laws and links it never saw. That is the gap this test aims at.

## Files

`lang.py` language · `sample.py` random expressions · `problem.py` problem
format · `check.py` checker · `laws.py` 50 law generators and random operators · `links.py`
bridge finder and held-out links · `gen.py` arms and test sets · `model.py`
transformer and beam search · `data.py` live data · `train.py` one arm ·
`evaluate.py` scoring · `selftrain.py` stage B · `brute.py`,
`brute_solve.py` brute-force baselines · `bridge.py` the bridge finder as a
tool · `reuse.py` cracking a hidden law (Test 4) · `report.py` status and verdict · `pod/run.sh` the whole test on a pod · `tests/test_all.py`
tests · `results/` committed results.
