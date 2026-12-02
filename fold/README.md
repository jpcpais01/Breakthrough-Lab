# Fold

A language model with no weights: a word's **kind** is the company it keeps,
a group of words that keeps the company of a single word **folds** into that
word, and the next word is guessed by **counting** on the folded sentence.
No gradient descent.

The rules of the test, fixed before any run: `PREREG.md`
Every version tried, with its numbers and failures: `DEVLOG.md`
The write-up: https://claude.ai/artifact/9nxhUyMgvQYR7LzCt5D2NX

## Result (2026-12-02, 9.8M training words, BLiMP test half, scored once)

| contestant | BLiMP test | held-out bits per word | processor time |
|---|---|---|---|
| 5-gram (exact words) | 53.5 | 7.31 | 12 s, 1 core |
| Fold with folding off (kinds only) | 58.6 | 7.45 | 90 s, 1 core |
| Fold | 58.8 | 7.41 | 15 min, 1 core |
| Transformer (4 layers, width 256) | 63.8 | 6.49 | 6.8 h, 2 cores |

Folding is worth 0.2 points; the rules asked for 2. **Folding is dead.** What is
left, kinds only, is a class-based n-gram (Brown et al. 1992).

Four explorations after the verdict, each with the line 60.5 on the dev half written
first, none met (`DEVLOG.md`, last sections; kinds only is 58.5 there):

| | what | trained | BLiMP dev | processor time |
|---|---|---|---|---|
| `far.py` | far kinds vote, fitted by rounds of counting | no | 59.2 | 4.5 core-minutes |
| `veto.py` | a kind expected often and never seen loses its share | no | not looked at | 1.5 |
| `product.py` | the kind a back-off drops keeps a vote that multiplies | no | 59.0 | 1.6 |
| `rest.py` | a small network learns what counting leaves over | yes | 59.9, 60.2 | 15, 35 |

A fifth, after all 12 looks were used, so judged on held-out text and the home-made probes
only: `ratio.py`, a chain of ratios (every longer context multiplies the guess of the shorter
one). It predicts better than every other counting model of the night, 7.31 bits per word
against 7.45 for kinds only, for 3 more seconds of counting, and with the cache 7.06, where
the transformer arrives after about 230 core-minutes. The grammar probes do not move.

A sixth, same judging: `ratio.py` with classes (the long context is asked only for a coarse
class of the next kind). The adjective probe rises from 0.62 to 0.69 at no cost in
prediction; the line was 0.75. `tests/hole_counts.py` counts how often the text shows the
hole that the exam asks about: 30 places in 9.8M words, one with a full stop.

A seventh: `ratio2.py` runs the same chain on Fold's folded stack. Far agreement 0.24 to
0.41 with prediction much worse (5.35 to 5.71 bits per kind); with the stack only voting,
0.33 for 0.06 bits. The line (0.45 with prediction no worse) is not met.

## Can counting spend more compute? Three ways, tried after the report

João asked whether there is really no way to spend more compute on counting. Three ways,
each with the line 60.5 on the open half of the exam written first (all in `DEVLOG.md`):

| way | open half of the exam | core-minutes | line 60.5 |
|---|---|---|---|
| the frozen counter, 9.8M words | 58.5 | 1.5 | |
| more text: 30M words | 59.85 | 4.0 | not met |
| many counters: six sizes of kinds on 9.8M words, mixed | 59.9 | 11 | not met |
| many rounds of fitting: 48 allowed, the fit stops itself after 11 | 59.5 | 5.5 | not met |
| more text and several counters: 400, 200, 300 kinds on 30M words | 61.25 | 9.0 | met (with a fourth: 60.8) |
| transformer on 9.8M words | 58.1, 61.7, 63.8 | 120, 360, 811 | |

So counting does turn compute into score, through text: each tripling of the words adds
points (2.8, 1.8, then 1.2 to 1.9 at 30M), still rising and a little more slowly each time,
and a second and third counter add about a point more.
The transformer reaches 61.25 at about 314 core-minutes. Not an equal-text race (the extra
20M words are Wikipedia, and the transformer was not given them), the open half only, and
several class n-grams mixed on more text is old practice. This machine stops at 30M words
(15 GB of memory; 44.6M words are all it can reach).

## The race on one pod (set up, not yet run)

João's unit is total cost. `RACE.md` holds the rules: on one pod, the transformer trains on
the graphics card for 1, 4 and 16 minutes, three counters count 30M and 100M words on the
processor cores, and each side pays the pod's price for its minutes. On the pod:

```
cd /workspace 2>/dev/null || cd ~; (git clone -q -b claude/project-thread-zut5za https://github.com/jpcpais01/breakthrough-lab fold-race 2>/dev/null || git -C fold-race pull -q); bash fold-race/fold/pod/go.sh
bash /workspace/fold-race/fold/pod/status.sh      # a status that fits in one paste
```

## Run it

```
pip install numpy numba torch tokenizers
python ../rhyme/get_data.py                                   # corpora and BLiMP, about 95 MB
python fold.py --fold off --half both --tag off               # kinds only, about 2 minutes, 6 GB of memory
python fold.py --fold learn --half both --tag learn           # Fold, learning its folds, about 15 minutes
python fold.py --fold final/rules.npy --half both --tag final # Fold with the folds of the final exam
python gpt.py train --hours 6.5 --tag main                    # the transformer contestant, 2 cores (took 6.8 h)
python tests/gpt_exam.py main test                            # its score on the test half
python far.py --alpha 30 --half dev                           # far words vote
python rest.py --minutes 15 --layers 2 --drop 0.25 --half dev # count the floor, learn the rest
python tests/product_look.py p1 2 0.4 8 0.3                   # product back-off
python tests/ratio_bits.py 2,2,0.5,0.3,0.3 1000               # chain of ratios: bits per word, with a cache, read alone
python tests/ratio_test.py 2,2,0.5,0.3,0.3 3,2,0.5,0.3,0.3,64 # chain without and with 64 classes: bits per kind and probes
python tests/hole_counts.py                                   # is the hole in the text at all?
python tests/stack_chain.py plain5 stack votes0.5             # the chain on plain words, on the folded stack, and with stack votes
python ../rhyme/get_data.py big                               # the rest of the Wikipedia sample, for the next three lines
FOLD_STREAM=big python fold.py --words 30000000 --fold off --half dev --tag big   # more text: 30M words, 10 GB of memory
for C in 400 200 300; do FOLD_STREAM=big MANY_WORDS=30000000 MANY_TAG=big python tests/many.py score $C; done
FOLD_STREAM=big MANY_WORDS=30000000 MANY_TAG=big MANY_ORDER=400,200,300 python tests/many.py combine 400 200 300
python far.py --alpha 30 --rounds 48 --half dev               # many rounds of fitting (stops itself)
python tests/alone_bits.py kinds                              # bits per word, every sentence read alone
python tests/alone_bits.py gpt main                           # the same for the transformer
```

`final/fold_final.npz` holds the frozen rule table and the kinds
(`python -c "import numpy as np; z=np.load('final/fold_final.npz'); np.save('final/rules.npy', z['rules'])"`
writes the table as `fold.py` reads it). Results land in `runs/*.json`.

## Files

| | |
|---|---|
| `kinds.py` | words sorted into kinds by the company they keep (exchange clustering) |
| `rules.py` | the reader: folds pairs on a stack, left to right |
| `company.py` | does a pair keep the company of a kind, on both sides? |
| `search.py` | the search for folds: company proposes, prediction can veto |
| `chain.py` | counting on what the reader shows (Kneser-Ney over chains of views) |
| `fold.py` | the model, the exams, the command line |
| `gpt.py` | the transformer contestant |
| `far.py`, `veto.py`, `product.py`, `rest.py` | the four explorations after the verdict |
| `ratio.py` | the chain of ratios (no exam look) |
| `ratio2.py` | the same chain over any reading: plain words or the folded stack |
| `tests/many.py` | several counters with different numbers of kinds, mixed word by word |
| `RACE.md`, `pod/` | the race on one pod: rules, and the scripts that run both sides and write the table |
| `probe.py`, `tests/frames.py` | home-made probes, so that BLiMP dev is looked at rarely |
| `tests/` | the diagnostics used during the night |
| `final/` | frozen rules and kinds, and the logs of the final exam, the search and the transformer |
