# Fold: log of the night (2026-12-02)

Every version that looked at the BLiMP dev half is listed here (the rules allow 12).
Numbers are on 9,800,024 words of training text, 399 kinds, unless said otherwise.
"Probe" is my own agreement probe (`probe.py`), used so that BLiMP dev is looked at rarely.

## Versions that looked at BLiMP dev

| look | version | what it is | BLiMP dev | held-out bits per word |
|---|---|---|---|---|
| 0 | 5-gram | exact words only (Kneser-Ney) | 53.59 | 7.31 |
| 1 | v0 | kinds as the floor under the 5-gram | 58.70 | 7.34 |
| 2 | v1 | kind first, then the word inside the kind | 59.30 | 7.45 |

The transformer (same text, 2 processor cores): 50.5 after 10 minutes, 58.1 after 60 minutes.

## What was tried, in order

**v0, kinds as the floor.** Words are sorted into 399 kinds by the company they keep
(exchange clustering on neighbours, 70 s). The 5-gram of exact words falls back on a
5-gram of kinds. +5.1 BLiMP points over the 5-gram.

**v1, the word is its kind times its share of the kind.**
P(word) = P(kind | kinds before) x P(word | kind, exact words before). The second factor is
computed exactly from the word 5-gram (checked: sums to 1). +0.6.

**v2, several witnesses averaged.** Four views of the last kinds (fine, coarse, skipping the
last word), averaged. Better bits, no better on the probe. Not looked at on BLiMP.

**Finding: where it fails.** Next to each other, agreement is learned (probe "near" 0.9).
Across an adjective it is weaker (0.6 to 0.7). Across a phrase ("the keys near the cabinet
are") it is wrong three times in four: every count-based view is pulled by the nearest noun.
This is the job for folding.

**Folding, first rule test: failed.** "Fold A B into Z if (P, Z) guesses the next word as well
as (A, B)". Biased (one side judged on text it had seen): 42,937 rules, mostly junk.

**Folding, second rule test: half right.** Same question asked fairly (count on one half of
the text, guess the other). Still rewarded relabelling: 4,884 rules, and the folded
sentence predicted worse than the plain one (5.534 against 5.487 bits per kind).

**Rules on trial with the real predictor.** Count on half the text, guess the other half,
give each place's gain to the rule that made the nearest folded item, drop the losers,
repeat. 2,108 rules survive and they look like grammar ("the dog" acts like "somebody",
"very funny" like "funny", "can still" like "can"). But the gain is tiny (5.483 against
5.487) and long-distance agreement does not move (probe far 0.25).

**Proof of the mechanism with hand-written folds (an oracle, not the method).**
Determiners and adjectives fold into their noun, a preposition takes its noun in, a noun
swallows the prepositional phrase after it. Reading only the folded sentence:
"the keys near the cabinet are" goes from 5% right to 84%, the three sister frames from
6 to 45% to 91 to 99%. So folding does make far agreement local, by counting alone.

**The catch.** On average prediction those same folds lose (the folded sentence forgets the
last word): 5.521 against 5.487 bits. A judge that only asks "does the folded sentence
predict better?" throws away exactly the folds that fix grammar.

**How to read plain and folded together (with the oracle folds).**

| way of combining | bits per kind | far frames (four with a prepositional phrase) |
|---|---|---|
| plain words only | 5.487 | 0.05 0.06 0.22 0.45 |
| folded stack only | 5.521 | 0.84 0.99 0.94 0.91 |
| product, shared part divided out | 5.595 | 0.63 0.47 0.97 0.31 |
| average, equal shares | 5.471 | 0.71 0.37 0.87 0.27 |
| average, shares tuned for prediction | 5.471 | 0.43 0.22 0.86 0.12 |
| geometric mean, equal powers | 5.465 | 0.53 0.63 0.79 0.84 |
| geometric mean, stack 0.7 | 5.477 | 0.77 0.88 0.89 0.87 |

Also tried and dropped: one chain that blurs items before dropping them (worse bits, the
Kneser-Ney counts do not suit blurred views), a chain with the head first and the last
word second, corrections from coarse kinds (the coarse kinds mix singular and plural
nouns, so they cannot carry number).

The geometric mean is the only way that both predicts better than the plain words and
fixes agreement. It is affordable because there are only 399 kinds to sum over.

**Current design.** The model reads the sentence twice. Where the two readings show the same
items, the plain reading speaks. Where they differ, the guess is the geometric mean of
the two. A fold is earned if that guess beats the plain reading on unseen text
(`search.py`).
