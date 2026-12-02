# The race on one pod (rules: fold/RACE.md)

Note: the costs below use the script's default price of $1.38 an hour, which is not this pod's price (not known when the race ran). Every cost scales with the price; the minutes are what was measured.

Pod: NVIDIA A40, 8 processor cores, 50 GB of memory, $1.38 an hour. Scores: open half of the exam, one run each.

Text, shared by both sides: 0.0 minutes to fetch and cut into words.

| transformer, minutes of training | exam | cost | passes over the text |
|---|---|---|---|
| 0.2 | 52.42 | $0.005 | 0.1 |
| 0.5 | 57.21 | $0.012 | 0.1 |
| 1.0 | 60.53 | $0.024 | 0.3 |
| 4.3 | 64.28 | $0.098 | 1.1 |
| 17.0 | 66.19 | $0.392 | 4.4 |

| counting, three counters | words | exam | minutes | cost | transformer at the same minutes | bits per word |
|---|---|---|---|---|---|---|
| point A | 30M | 61.32 | 0.30 | $0.007 | 54.02 | 8.074 |
| point B | 100M | 62.11 | 0.69 | $0.016 | 58.49 | 8.146 |

Point A, each counter alone: 400 kinds 60.03, 200 kinds 60.59, 300 kinds 60.47. Seconds: exact words 1, neighbours 1, sorting into kinds 13, counting with kinds 2. Card memory 7.2 GB.
Point B, each counter alone: 400 kinds 61.84, 200 kinds 61.60, 300 kinds 62.07. Seconds: exact words 2, neighbours 3, sorting into kinds 30, counting with kinds 6. Card memory 22.1 GB.
Point A again with other first guesses of the sorting: 61.02 in 0.31 minutes, 61.05 in 0.30 minutes (the run above: 61.32).

Line 1 (counting holds on the pod): AHEAD at every point measured (point A by +7.30, point B by +3.62).
Line 2 (the slope holds, 100M words): 62.11, still rising, more slowly (between 61.75 and 62.5).
