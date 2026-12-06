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
| E2 | `dev+random30`: 30% random operators, 60 CPU minutes | 49%: telegraph 53%, Fisher 68%, Burgers 68%, partition 7% (random operators could still copy a dev operator: 0.075% of draws matched Burgers) |
| E3 | `dev6+random30`: leak guard on, training bridges up to 6 operations, 60 CPU minutes | 47%: telegraph 55%, Fisher 57%, Burgers 65%, partition 11% |
| E4 | `dev6+random50`: as E3 with 50% random operators | 59%: telegraph 62%, Fisher 88%, Burgers 69%, partition 16% (bridges: spring energy 24%, power 79%, arc length 77%, Wronskian 14%, curvature 3%, tanh velocity 9%) |
| E5 | `dev6+random70`: as E3 with 70% random operators | 61%: telegraph 67%, Fisher 81%, Burgers 80%, partition 15%, but bridges fell (power 28%, spring energy 18%, arc length 74%, Wronskian 14%, curvature 0%, tanh velocity 7%): the pod uses 50% |
| SB3 | self-training from E3, 6 rounds, same settings as SB2 | 47% → 67% (telegraph 55 → 49, Fisher 59 → 81, Burgers 65 → 75, partition 11 → 61) |
| brute force | `brute_solve.py`, 10 s per problem, first 50 problems | 53%: telegraph 42%, Fisher 56%, Burgers 60%, partition 54% |

E1 on the unseen dev bridges (10 tries, old test sets): arc length 88%,
power 69%, spring energy 17%, Wronskian 7%, tanh velocity 1%, curvature 0%.

Unseen dev bridges, 10 tries (100 problems each):

| Bridge | tier | E1 | E2 | E3 |
|---|---|---|---|---|
| spring energy | near | 17% | 28% | 19% |
| power | far | 69% | 72% | 75% |
| arc length | far | 88% | 85% | 78% |
| Wronskian | far | 8% | 6% | 20% |
| curvature | long | 0% | 1% | 0% |
| tanh velocity | long | 1% | 1% | 13% |

E1 to E3 drew training bridges with dev link shapes left out. Later code
also leaves out far and long dev links by skeleton (signs, parameters and
numbers dropped); that removes about 0.1% of training bridges and did not
apply to these runs.

Long bridges, from E3:

| Run | What | Result |
|---|---|---|
| SB4 | self-training on the two long dev bridges, stopped after 2 rounds | curvature 0 → 30 → 98%, tanh velocity 13 → 97 → 100%: round 1 found the law on 2% and 12% of the posed pairs, and training on those few taught it |
| R1 | `reuse.py`: 50 fresh pairs per family, keep every checked law, score the 100 test pairs | brute force (10 s a pair) cracked tanh velocity (90% of pairs) and the Wronskian (96%) but no curvature pair; the model (8 beams, 16 samples, no training) cracked all three, curvature from 1 pair of 50. Every cracked family: 100% of test pairs |

So for a family of pairs with one hidden law, stage B on bridges is reuse:
one pair cracked with the general law is enough. The fair comparison is
therefore family against family with the same reuse for brute force, which
became Test 4.
