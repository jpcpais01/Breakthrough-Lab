# Slots kill test (2026-12-03): KILLED

Idea: a small transformer core plus a 262k-slot product-key memory whose slot values learn with a
running-average step (beta / count), so a fact is stored at its first sighting. Write-up and lines:
Claude Doc "Slots: learn a fact at its first sighting". Rules: `PREREG.md`. Log: `DEVLOG.md`.

## Result (test split, mean of 3 seeds, settings chosen on dev)

| arm | sightings to 50% (k50) | facts seen 1 to 4 times | at 320 sightings |
| --- | --- | --- | --- |
| A plain transformer, lr 1e-3 | 65.9 | 0.6% | 65.0% |
| B + memory, Adam values | 61.2 | 0.6% | 55.2% |
| C Slots, beta 1e5 | 107.2 | 0.6% | 52.6% |
| D 4-word counter | never (under 0.5% at every bin) | 0.1% | 0.5% |

Kill line met: Slots needs 1.75x MORE sightings than the published memory design, not 3x fewer.

## What it showed
- No neural design learns a fact from 1 to 8 sightings here, even asked in the exact phrasing it read and even
  when the sighting came in the last quarter of training (`drift.py`). The counter does: 11% at 1 sighting, 33% at 4.
- The step-size half of the diagnosis held on one seed: at lr 3e-4 the dense model needs over 320 sightings,
  at 1e-3 about 50, and at 3e-3 or 1e-2 it breaks.
- The storage half failed: the learned keys sent many people to the same few slots (14k to 27k of 262k used).
  Fixed random keys (follow-up) spread it a little (34k) and changed nothing.
- Reading: the slot cannot hold a person's fact unless the query already says WHICH person, and the core only
  learns to carry the name into the query after it has seen many facts. The bottleneck is binding the entity
  into the address, not the write rule.

## Reproduce
`python3 world.py` (builds the world), `sh queue.sh jobs1.txt` (and jobs2 to jobs4), `python3 counter.py`,
`python3 summ.py test A_lr1e-3_ B_v1_ C_b1e5_`, `python3 drift.py`. CPU, about 4 minutes per run on 4 cores.
