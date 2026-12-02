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
| Transformer (4 layers, width 256) | still training | still training | 6.5 h, 2 cores |

Folding is worth 0.2 points; the rules asked for 2. **Folding is dead.** What is
left, kinds only, is a class-based n-gram (Brown et al. 1992).

Two explorations after the verdict, on the dev half (`DEVLOG.md`, last sections):
far words voting by counting (`far.py`, +0.7, dropped) and a small trained
correction on top of the counted model (`rest.py`).

## Run it

```
pip install numpy numba torch tokenizers
python ../rhyme/get_data.py                                   # corpora and BLiMP, about 95 MB
python fold.py --fold off --half both --tag off               # kinds only, about 2 minutes, 6 GB of memory
python fold.py --fold learn --half both --tag learn           # Fold, learning its folds, about 15 minutes
python fold.py --fold final/rules.npy --half both --tag final # Fold with the folds of the final exam
python gpt.py train --hours 6.5 --tag main                    # the transformer contestant, 2 cores
python tests/gpt_exam.py main test                            # its score on the test half
python far.py --alpha 30 --half dev                           # exploration 1
python rest.py --minutes 5 --half dev                         # exploration 2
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
| `far.py`, `rest.py` | the two explorations after the verdict |
| `probe.py`, `tests/frames.py` | home-made probes, so that BLiMP dev is looked at rarely |
| `tests/` | the diagnostics used during the night |
| `final/` | frozen rules and kinds, and the logs of the final exam, the search and the transformer |
