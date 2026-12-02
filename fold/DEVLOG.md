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
| 3 | c3_r2 | v1 with the folds learned by company (8,404 rules), stack power 0.5 | 59.02 | 7.41 |
| 4 | oracle | hand-written folds (not the method), stack power 0.7 | 58.68 | |
| 5 | words vote | folding off, exact words vote on the kind (power 0.5) | 57.13 | 7.23 |
| 6 | C800 | folding off, 799 kinds | 57.37 | 7.42 |
| 7 | C200 | folding off, 199 kinds | 59.48 | 7.51 |
| 8 | final control | folding off, 399 kinds, the code as frozen | 58.51 | 7.45 |

Look 2 and look 8 are the same idea (kinds only, 399 kinds, the same kinds file) and differ
by 0.8 points: between them the counting of kinds moved from the plain 5-gram code to the
chain code. I did not chase it. Read differences under a point between versions as noise.

The transformer (same text, 2 processor cores): 50.5 after 10 minutes, 58.1 after 60 minutes,
61.7 after 180 minutes.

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

**Do the hand-written folds pay under the search's judge? Yes, all of them.** Gain per place
where the fold is the nearest folded item in sight (geometric mean, equal powers):
determiner into noun +0.07 bits, adjective into noun +0.09, preposition takes its noun in
+0.08, noun takes the phrase in +0.06. So a judge that asks "do both readings together
predict better than the plain one?" agrees with grammar. (`tests/oracle_trial.py`)

**Control: is folding only a longer memory? No.** A plain 6-gram of kinds gains 0.004 bits
per kind over the 5-gram (5.4806 to 5.4767). The folds the search earns in its first round
gain 0.07. (`tests/longer.py`)

**Side finding: the exact words can vote on the next kind too.** Multiplying in the guess of
the exact-word 5-gram (power 0.5) predicts held-out text better than either alone: 7.23 bits
per word against 7.42 (kinds) and 7.31 (the 5-gram). But the agreement probe drops (0.58 to
0.55), so prediction and grammar are not the same thing. Kept as a switch (`words_say`),
off by default. (`tests/words_say.py`)

**A second home-made probe: holes.** "i know what the man found ." against "i know that the
man found ." and the mirror with the object present. Without folding the model always
prefers "that": 0.49 on average (0.1 to 0.16 where "what" is right). Same picture as the two
BLiMP paradigms at 0.10. (`tests/frames.py`, `gaps`)

## The search for folds (the long part of the night)

**Search 1: any pair, either item as the head, judged by prediction.** Every frequent pair
is tried both ways (left into right, or left takes right in) and kept if both readings
together then predict unseen text better. Two things went wrong.
First a bug in my judge: from round 2 on, a new fold was credited with the whole gain over
the plain reading, including what earlier folds had already won. Fixed: a fold on trial is
now judged against the model as it stands, and has to win steadily (total gain more than
twice what luck would give).
Second, and deeper: the folds that predict best are not the folds of grammar. The search
merges function words ("of the" becomes one item) and lets "the" swallow its noun, because
the plain reading already knows the last words and the folded reading does best by showing
something else. Bits improve (5.487 to 5.458 per kind) and agreement does not move at all
(far 0.25). Average prediction is nearly blind to grammar: the verb after a long subject is
a small part of all words.

**Search 2: company proposes, prediction can only veto.** Back to the idea as first written:
a group of words that keeps the company of a single word is that word. For every frequent
pair on the stack I compare its company (the item to its left, the word to its right) with
the company of every kind, on both sides at once (`company.py`). Some of what it finds on
plain text, before any folding:

    "the dog"      keeps the company of   somebody / everybody
    "the uk"                              europe / england
    "want to"                             wanna
    "going to"                            gonna
    "what is"                             what's
    "put it"                              sit / stay      (a verb with its object acts like a verb without one)
    "very funny"                          funny
    "little dog"                          dog
    "in london"                           himself / itself  (a phrase that follows a noun or a verb)
    "in the kitchen" (after round 1)      outside / inside

Yardstick for "keeps the company": a kind's own words are typically 1 to 1.5 bits away
from their kind on each side (`tests/member_dist.py`); a pair is proposed when some kind is
within 2 bits on both sides.
Requiring every proposal to pay in prediction keeps only 787 of 4,756 and throws away the
phrases ("in the kitchen" as "inside" does not predict better, it only parses better).
Keeping every proposal unless it surely loses keeps 4,616 and predicts better than search 1
did (gain 0.053 bits per word against 0.034). So company alone is the better judge.

**A fold must keep its head.** With the nearest kind always chosen, "the keys near the
cabinet" folded into "water" (a mass noun, singular) and the plural was lost. Rule added:
if a pair keeps the company of one of its own two items, it folds into that item; only
otherwise into the nearest other kind. Then "the keys near the cabinet", "the keys behind
the old cabinet" and "the boys that the teacher likes" all read as the plural kind of
"keys" and "boys", and the far probe moves for the first time with learned folds:
0.22 to 0.32 after two rounds (0.35 with the stack at power 0.7).

**Tried and set aside: a reader that waits.** A pair on top of the stack waits while the
next word can still start a phrase that joins it (so "of" is not folded away before its
noun arrives). The first two versions left items stuck under words that never joined them.
The idea is right for English but needs folding below the top of the stack; not finished
tonight (`rules._read`, `wait=True`).

**More rounds, more pairs.** Rounds 3 to 5 of the company search add rules (10,949, 13,065,
14,172) while the gain on unseen text falls (0.049, 0.044, 0.040, 0.036 bits per word), so
the search now stops when a round does not improve it: two rounds. Asking for pairs seen 30
times instead of 100 gives 9,782 rules in round 1 and the same picture (far 0.24).

**Other ways to let the folded reading speak.** The less convinced of the two readings
speaks (minimum): with the hand-written folds far 0.44 and no gain in bits. The kinds
raised to a power above 1 (louder kinds, quieter exact words): probe 0.59 to 0.60 and bits
much worse (8.0 to 11.7). Neither kept.

**Does anything written by hand move BLiMP? Barely.** The hand-written phrase folds (look
4) lift one family of 67 by 15 points (agreement across "of the ...") and lose 5 to 17
points on seven others, because a folded determiner or quantifier is no longer in sight
when its noun arrives. With clause folds added (subject into verb) the holes probe goes
from 0.49 to 0.53. So the ceiling of folding as built is a fraction of a point.

**Where the points are lost.** 19 of the 67 families are below 45%, some at 10 to 12%. They
come in mirrored pairs ("... what he described ." against "... that he described ."): the
model prefers the commoner word and cannot see the hole at the far end. Bringing those
families to a coin flip would be worth 5 points. Folding phrases does not touch them.

**Kinds, coarser or finer.** 199 kinds 59.48, 399 kinds 58.51, 799 kinds 57.37 on BLiMP dev;
held-out bits 7.51, 7.45, 7.42. Grammar wants coarse kinds, prediction wants fine ones.

## Design frozen at 09:51 UTC and the final exam

Fold = 399 kinds + the 8,404 folds of two rounds of the company search (`data/rules_c3_r2.npy`),
stack power 0.5. Control = the same with folding off. Scored once on the test half
(`runs/final.sh`, `runs/final.log`).

| contestant | BLiMP test | BLiMP dev | held-out bits per word |
|---|---|---|---|
| 5-gram | 53.53 | 53.59 | 7.31 |
| Fold with folding off (kinds only) | 58.56 | 58.51 | 7.45 |
| Fold | 58.77 | 59.02 | 7.41 |

- Kill line 1 (Fold at least 5 points above the 5-gram): met, by a hair (+5.2).
- Kill line 2 (folding worth at least 2 points): **not met** (+0.2). By the rules written
  before the test, folding is dead and what is left is a known method (a class-based
  n-gram, 1992).
- Win line (Fold at least equal to the transformer's final score): not met (the
  transformer was already at 61.7 on dev after 3 of its 6.5 hours).
