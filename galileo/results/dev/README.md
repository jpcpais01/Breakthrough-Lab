# Development runs (night of 2026-12-06, cloud CPU, 4 cores)

Tuning was done only on the development split: dev laws `waves.telegraph`,
`heat.fisher`, `fluids.burgers`, `statmech.partition_from_energy` and six dev
bridges. No test law or test link was scored. Model: 3.2M weights (width 192,
3 + 3 layers), batch 64, learning rate 5e-4.

| Run | What | Result (solve@10 on unseen dev laws, mean of 4) |
|---|---|---|
| E1 | `dev` arm, 60 CPU minutes, 16k steps, 1.0M problems (45% fresh) | telegraph 27%, Fisher 9%, Burgers 17%, partition 5% (old test sets with repeats) |
| SB1 | self-training from E1, 6 rounds | 15% → 46%, **not counted**: the bank could hold test problems |
| SB2 | self-training from E1, 6 rounds, test problems excluded | 14% → 39% (Burgers 17 → 53, Fisher 9 → 51, telegraph 27 → 35, partition 3 → 17) |
| SB2 control | same rounds and minutes, ordinary training only | 14% → 13% over 4 rounds (stopped early: flat) |

E1 on the unseen dev bridges (10 tries, old test sets): arc length 88%,
power 69%, spring energy 17%, Wronskian 7%, tanh velocity 1%, curvature 0%.
