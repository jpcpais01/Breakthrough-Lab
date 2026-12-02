# Fold: rules fixed before any run

Written 2026-12-02 at about 06:10 Lisbon time, before any Fold code had
produced a number and before the transformer had been scored on anything.

## The idea in three sentences

1. A word's **kind** is the company it keeps: words are grouped so that
   the kind of a word predicts the kinds of its neighbours as well as possible.
2. A group of words that keeps the company of a single word **is** that
   word: if looking at "what came before the pair, then one word of kind Z"
   predicts what comes after the pair at least as well as looking at the
   pair itself, the pair is folded into Z. Folding repeats, so a long
   phrase shrinks to one item and far words become neighbours.
3. Prediction is counting on the folded sentence: exact words where they
   have been seen together, kinds of folded items where they have not.

No weights, no gradient descent, no learning rate. Every part is a sum
over the text (counts), and every decision is a comparison of sums.

## The claim under test

Grammar that a counter cannot learn from 10M words (it has never seen
"these casseroles" or "the keys to the cabinet are") comes from kinds and
folding, at a cost of minutes on a laptop processor, and matches what a
transformer trained by gradient descent learns from the same words.

## Where this comes from, said plainly

The principle is old: Zellig Harris (1946) defined phrases as groups
that can stand where a single word stands; word classes from neighbour
counts go back to Brown et al. (1992) and Kneser and Ney (1993);
Alexander Clark (2001) induced phrase rules from the contexts of word
sequences. What I do not know of, and what is tested here: the rule
"fold if it predicts the future at least as well" as the only test for
a phrase, used to build a complete predictor with no trained weights,
and examined on BLiMP against a transformer on equal data. The sceptic
says "this is a class-based n-gram from 1992". That is contestant 2.

## Text, exam and scoring

- Text: the Stage A stream of the Rhyme test, 10,000,008 words
  (AO-CHILDES interleaved with the start of `wikipedia1.txt`),
  lowercased, punctuation split off. The last 199,984 words are held
  out: no contestant counts or trains on them.
- Every contestant may use the spelling of words. Fold may read the
  training text as many times as it likes; so may the transformer.
- BLiMP, 67 paradigms. Pairs 0 to 499 of each are the dev half, pairs
  500 to 999 the test half. Development looks at the dev half only; the
  test half is scored once, at the end, for every contestant.
- A sentence's score is the sum of the log probabilities of its words
  given a full stop as the start. A tie counts as wrong.
- The BLiMP score is the mean over the 67 paradigms.
- Also reported: bits per word on the held-out text, and seconds of
  processor time to learn.

## Contestants

1. **Fold**, the full method.
2. **Fold with folding off**: kinds only (the 1992 sceptic).
3. **5-gram**: interpolated modified Kneser-Ney on words (the same code
   as in the Rhyme test, 30,000-word vocabulary). It scored 53.5 on the
   test half after the full 10M words.
4. **Transformer**: a GPT trained by gradient descent on the same
   training words. Settings fixed now, after a speed measurement only:
   BPE with 8,000 pieces (it sees word endings and has no unknown
   words), 4 layers, width 256, 4 heads, context 128 pieces, tied
   embeddings, dropout 0.1, AdamW (rate 8e-4, warmup 2%, cosine decay,
   weight decay 0.1, clipping 1.0), batches of 32 x 128 pieces, one
   seed. It gets 2 of the 4 processor cores for 6.5 hours, about 9
   passes over the text. It is scored on BLiMP dev at 10, 60 and 180
   minutes too, so that it can be compared at equal processor time.

Outside reference, on a different 10M-word corpus (BabyLM strict-small,
from Papusoi and Nisioi 2025): LSTM about 66, GPT-BERT about 79 to 80.

## Lines, fixed now

- **Kill line 1.** Fold is less than 5 BLiMP points above the 5-gram on
  the test half: the idea is dead.
- **Kill line 2.** Folding off costs less than 2 points on the test
  half: folding is dead, and what is left is a known method.
- **Win line.** Fold scores at least as high as the transformer's final
  score on the test half.
- Between the lines: reported as it is, with no adjective.
- At most 12 logged versions of Fold may look at the dev half. Each is
  written in `DEVLOG.md` with its numbers, including the failures.
- The transformer here is small and trained on a processor. If Fold
  wins, the claim is "beats a small transformer at equal data and far
  less compute", and the next step is the same race against a
  well-trained one on the pod. It is not "beats transformers".

## What is not tested tonight

Memory for single facts and for made-up names (where Rhyme's tape
scored 100% and counting scored 0%). Fold as written keeps no tape.
