# The pair: counter and transformer score the exam together (rules: fold/RACE.md)

As printed on the pod, 2026-12-02 19:20 UTC, code 340cf6d. The five saved transformers reproduced their race scores to four places (0.5242, 0.5721, 0.6053, 0.6428, 0.6619). The counters were made again: A (30M words) 0.30 minutes, exam 60.94; B (100M words) 0.68 minutes, exam 62.53.

A sentence's score is the sum of the two log-probabilities, no weights. Open half of the exam.

| transformer, minutes | alone | with counter | pair | total minutes | transformer alone at the total minutes | pair ahead by | counter's score counted half / twice |
|---|---|---|---|---|---|---|---|
| 0.22 | 52.42 | A (30M words, 60.94) | 57.15 | 0.52 | 57.03 | +0.12 | 55.27 / 58.84 |
| 0.22 | 52.42 | B (100M words, 62.53) | 58.42 | 0.90 | 59.77 | -1.35 | 56.26 / 60.03 |
| 0.53 | 57.21 | A (30M words, 60.94) | 59.49 | 0.83 | 59.38 | +0.11 | 58.56 / 60.18 |
| 0.53 | 57.21 | B (100M words, 62.53) | 60.44 | 1.21 | 60.91 | -0.47 | 59.55 / 61.16 |
| 1.05 | 60.53 | A (30M words, 60.94) | 61.52 | 1.34 | 61.19 | +0.32 | 61.39 / 61.51 |
| 1.05 | 60.53 | B (100M words, 62.53) | 62.02 | 1.72 | 61.86 | +0.16 | 61.76 / 62.46 |
| 4.27 | 64.28 | A (30M words, 60.94) | 64.06 | 4.56 | 64.37 | -0.31 | 64.38 / 63.29 |
| 4.27 | 64.28 | B (100M words, 62.53) | 64.39 | 4.94 | 64.48 | -0.10 | 64.66 / 63.76 |
| 17.03 | 66.19 | A (30M words, 60.94) | 65.43 | 17.33 | 66.21 (past its longest run) | -0.78 | 66.15 / 64.22 |
| 17.03 | 66.19 | B (100M words, 62.53) | 65.84 | 17.71 | 66.24 (past its longest run) | -0.40 | 66.32 / 64.84 |

The line (pair with counter B at the transformer's two longest runs): -0.10 and -0.40. Counting adds nothing to a trained transformer (under 0.3 at both).
