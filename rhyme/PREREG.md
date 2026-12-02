# Rhyme: rules fixed before any run

Written 2026-12-02, before any Rhyme code had produced a number.
The idea itself: https://claude.ai/artifact/NFQWcYAfoZoZfGDn22Lhue

## The claim under test

Abstraction can grow from remembered moments and earned likeness alone:
no weights, no gradient descent, one read of the data. If true, Rhyme
learns grammar it was never shown word for word, and it does so faster
(in words read) than a transformer.

## Closest prior work (checked 2026-12-02) and the sceptic's arms

1. Memory-based Language Models, van den Bosch et al., arXiv 2510.22317.
   One pass, no gradients, nearest neighbour over exact words in a window
   of 4. No learned similarity, no binding. Stays behind GPT-2.
2. Induction-head n-gram models, Kim et al., arXiv 2411.00066. Exact
   n-gram lookup plus fuzzy copying from the context, but the fuzzy
   similarity comes from a transformer trained by gradient descent.
3. SoftMatcha 2, Yoneda et al., arXiv 2602.10908. Soft pattern search
   with word substitution over huge corpora. A search tool, not a learner.

The sceptic says: "this is only an n-gram counter" and "this is only a
memory". Both are contestants below (the 5-gram, and Rhyme with sameness
switched off).

## Two stages

**Stage A, development, on Claude's cloud machine.** HuggingFace and OSF
are blocked there, so the official BabyLM corpus cannot be fetched.
Stream: AO-CHILDES (4.96M words of speech to children) interleaved with
the first 5.04M words of `wikipedia1.txt`, both from the public BabyBERTa
repository, 10M words in total. Rhyme's design may be changed during
Stage A. Every version tried is logged in `DEVLOG.md` with its numbers,
including the ones that failed.

**Stage B, official, on a RunPod CPU pod.** The BabyLM strict-small
corpus (10M words), read once. Rhyme's code and settings are frozen
before Stage B starts. One run decides.

## Shared rules

- One closed word vocabulary for every contestant: the 30,000 most
  frequent words of the stream, one `<unk>` word for everything else, and
  a block of reserved made-up words used only by the probes.
- Text is lowercased and punctuation is split off, the same for all.
- BLiMP is split in two: pairs 0 to 499 of each of the 67 paradigms are
  the dev half, pairs 500 to 999 the test half. Development may look at
  the dev half only. Reported numbers come from the test half.
- A tie on a BLiMP pair counts as wrong. (The official evaluator counts
  ties as correct, which gives a word-frequency score 66% for free.)
- BLiMP score is the mean over the 67 paradigms.
- Models are frozen during every exam.

## Contestants

1. Rhyme.
2. Rhyme with sameness off: no word may stand in another word's seat.
3. Interpolated modified Kneser-Ney 5-gram, counts updated online.
4. A small causal transformer, one pass over the stream in order.
5. The same transformer, unlimited passes, shuffled, tuned.

Contestants 4 and 5 need a GPU and run on the RunPod 5090.
Published reference points on BabyLM strict-small (Papusoi and Nisioi
2025): KenLM 5-gram 63.4, LSTM about 66, GPT-BERT about 79 to 80 (their
evaluator counted ties as correct).

## Measures

1. **Learning curve.** Each contestant predicts every word before
   reading it. Reported: mean bits per word over the second half of the
   stream up to each checkpoint, at 10k, 100k, 1M and 10M words.
2. **Grammar.** BLiMP test half.
3. **Binding in context.** 1,000 items built from four templates with
   made-up names that never occur in the stream. Two worked examples,
   then a third to complete. The model must give the right name a higher
   probability than the other name in the item. Half the items need the
   earlier name, half the later one, so "copy the most recent name"
   scores 50%.
4. **Told once.** 100 invented facts are placed once in the stream, about
   one million words before the end. After the stream, the model must
   prefer the right answer over the answer of a different invented fact.

## Lines

Decided on Stage B. Stage A reports the same numbers as a preview.

- **Win:** Rhyme is at or above the unlimited-pass transformer on BLiMP,
  and its bits per word are below the one-pass transformer's at every
  checkpoint.
- **Kill:** Rhyme is less than 5 BLiMP points above the 5-gram, or
  switching sameness off costs it less than 2 BLiMP points.
- **In between:** a memory trick, not a new basis. One round of fixes at
  most, then stop.

If Stage A, after development, already meets a kill line, that is
reported and no pod is rented.

## Limits on development

At most 12 logged versions in Stage A. No change to these rules after
the first number is seen, except additions marked with their date.
