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
| 9 | far vote | after the verdict: kinds only, far kinds vote by scaling rounds (`far.py`) | 59.21 | |
| 10 | rest r2 | after the verdict: kinds only plus a trained correction, 1 layer, 5 minutes (`rest.py`) | 59.86 | 7.32 |
| 11 | rest r5 | the same, 2 layers, 15 minutes | 60.19 | 7.29 |
| 12 | product | after the verdict: kinds only, falling back on a product, no training (`product.py`) | 58.99 | 7.39 |

All 12 looks are used. Nothing after look 12 has seen the exam.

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

## After the verdict: an exploration (not part of the Fold test)

Written at 10:03 UTC, before any number. Tonight showed that the exam is lost where a word
depends on a far word ("what ... described ." against "that ... described ."), and that
bringing far words close by folding does not fix it. Question: can a far word simply be
given a vote, by counting?

Method. For every triple (a kind seen earlier in the sentence, the kind of the last word,
the kind of the next word), compare how often the next kind came with how often the kinds
model expected it there. The ratio observed / expected multiplies the model's guess. A few
rounds, each one a pass of counting against the model as it stands. The expected counts
are taken on text the kinds model did not count (it counts one half, the ratios are taken
on the other). This is not new: it is iterative scaling (1972), and far-word features are
Rosenfeld's "triggers" (1994), here over kinds instead of words. The question is only what
it scores per second of processor.

Lines, fixed now. Selection on the dev half only. If the best version is not at least 2
points above kinds only on dev (58.51, so 60.5), it is dropped. If it is, it is frozen and
scored once on the test half, and judged against the transformer at equal processor time.

**Result of the far words' vote (`far.py`).** Counting takes under 3 minutes on one core.
It predicts unseen text better than all the folding did: 0.11 bits per kind gained on
watched text (folding: 0.05), 5.426 against 5.487 on the held-out text with the full
kinds model. On BLiMP dev: 59.21 against 58.51 (look 9). +0.7, under the 2 points asked:
**dropped**. Settings compared on watched text only (`tests/far_grid.py`): far kind alone
5.399, with the last kind and small counts damped 5.370 (used), with a sureness test 5.387
to 5.411.

Why it does not reach the exam (`tests/far_explain.py`, `tests/parts.py`):
- The text disagrees with the exam's contrast. After "what ... found" a full stop is
  *less* common than the kinds model expects (most such sentences are questions and end in
  "?"), after "that ... found" more common (relative clauses). A pair of words is not
  enough to see the hole; it takes the main verb, "what" and the missing object together.
- The exam often turns on one word inside a kind. "ever" shares its kind with "never,
  always, still"; "herself" with "himself, themselves". A vote on kinds cannot tell them
  apart, and the exact-word counts that could are local.
- Per family, the margin between the good and the bad sentence splits into a kind part and
  a word part (`runs/parts_dev.json`). The two worst families ("what" against "that" with
  a hole) are lost by 6.3 bits in the kind part, and their mirror families are won by the
  same 6.2 bits: the model simply prefers "that" and gives the hole 0.1 bits.

## Exploration 2: count the floor, learn only the rest

Written at 10:22 UTC, before any number. Tonight's models stop improving once the counting
is done, while the transformer keeps climbing with hours. João asked how a model that does
not train can use more hours. The obvious answer to test: let counting do what it does in a
minute (words, kinds, the local guess), and let a small trained part learn only the
correction. Because the counted guess already explains the nearby words, what is left in
the error should be mostly the far structure, so the gradient goes there.

Method. The kinds model counts one half of the text. On the other half a small network
(the last 12 kinds of the sentence, one hidden layer) is trained by gradient descent to add
a correction to the logarithm of the kinds model's guess. It starts at zero correction, so
it starts exactly at kinds only. Not new in its parts: learning what an n-gram leaves over
is Li et al. 2022, a window network over classes is Bengio 2003 with Brown 1992. This is a
measurement of climb per processor-minute, not a new architecture.

Lines, fixed now. Dev half only. If within 20 minutes on 2 cores (everything included) it
is not at 60.5 on dev (2 points over kinds only), dropped. If it is, frozen, scored once on
the test half, and compared with the transformer at equal processor time.

**First result of the learned correction (`rest.py`, run r2).** One hidden layer of 512, the
last 12 kinds, 414,607 weights. Preparation 3 minutes on one core (the kinds model's guesses
at 4.9M places), training 5 minutes on two cores, 4.3 passes. Held-out text: 5.352 bits per
kind against 5.487 (word bits 7.32 against 7.45): more than twice the gain of the far
words' vote. BLiMP dev 59.86 against 58.51 (look 10): +1.35 after 8 minutes. My own probes
do not move (far agreement 0.24, holes 0.51): the correction learns what pays most in
bits first, and that is not agreement.

**Next: weigh the choice between siblings.** The night's lesson is that average prediction
is nearly blind to grammar. The exam's contrasts are mostly choices between sibling kinds
("is" or "are", "dog" or "dogs"). The kinds come in 64 coarse groups (from company again);
the usual loss is the sum of "which group" and "which kind inside the group". Run r3
weighs the second four times as much. Written before its result.

**r3, siblings weighed four times: no.** Held-out 5.381 bits per kind (r2: 5.352), probes
unchanged (far 0.25, holes 0.51). Not looked at on BLiMP.

**r4, look-up by kind of thing: no.** The network also sees, for each of the 64 coarse
groups of kinds, the first and the latest kind of that group in the sentence (so "the first
noun of the sentence" sits at a fixed place whatever the distance). Three times slower per
step; after 6 minutes 5.400 bits per kind, far agreement 0.22, holes 0.49. Not looked at on
BLiMP.

**What the correction does not learn in minutes.** Frame by frame, the margin for "the keys
near the cabinet are / is here" stays where the kinds model put it: 4.6 bits for the wrong
verb before, 4.2 (r2) and 4.6 (r4) after. The gain in bits comes from many small far
regularities; agreement across a phrase is a rare event and stays unlearned in minutes.

**r5, the run for the 20-minute line.** Two hidden layers of 512, dropout 0.25, 15 minutes
of training on two cores, started 10:57 UTC (killed for memory by a check of mine at 11:01,
started again at 11:02, same settings). With preparation and counting that is about
35 core-minutes, inside the 40 the line allows. Written before its result.

**A check on the 5-gram contestant (`tests/words_only.py`).** The registered 5-gram has a
30,000-word vocabulary; Fold knows every spelling. The same exact-word 5-gram with all
148,124 spellings scores 54.21 on BLiMP dev against 53.59 (92 of 33,500 pairs still tie and
count as wrong; the kinds model ties on 7). So 0.6 of the gap to the 5-gram is vocabulary,
and kill line 1 (+5.2 on the test half against the registered 5-gram) would be about +4.6
against a 5-gram with the full vocabulary: met by the letter of the rules, not with room.

**Two papers opened this morning.** Papusoi and Nisioi 2025 (a plain 5-gram at 63.4 on a
different 10M-word corpus, with a scorer that counts ties as right: absolute numbers are not
comparable across set-ups; no class-based n-gram, no compute comparison reported). Manna,
Snyder and Tabor 2026 (a transformer on 100M words prefers the ungrammatical sentence in
nearly a third of BLiMP families, early and persistently): the mirrored-pair failure is not
special to counting.

**What the transformer knows that counting does not (`tests/gpt_probe.py`).** The saved
transformer after about 5 of its 6.5 hours, on my own probes, against the kinds model:

| probe | kinds only | transformer |
|---|---|---|
| agreement, neighbours ("these dogs") | 0.91 | 0.96 |
| agreement across one adjective ("these big dogs") | 0.62 | 0.89 |
| agreement across a phrase ("the keys near the cabinet are") | 0.22 | 0.47 |
| holes ("i know what the dog found .") | 0.49 | 0.65 |

The largest gap is the smallest distance: one adjective in between. Frame by frame the
kinds model is 3 bits in favour of the right noun there ("look at these big dogs / dog")
and the exact words take 2 of them back (the singular is the commoner word). The reason is
the back-off: when "at these big" is rare, the count falls back on "big" alone and forgets
"these", so about a tenth of the guess leaks to the wrong number. Counting with back-off
cannot skip a word. Four BLiMP families test exactly this (determiner and noun with an
adjective between, 0.53 to 0.60 now): worth up to 1.8 points.

**Far words' vote, second version (written before its result).** The first version damped
small counts so hard (alpha 30) that it also ignored clear absences: "these big" followed
by a singular kind, expected 9 times and seen 0 times, moved by a quarter of a bit. New
rule, in the spirit of the fold trial: the counted text is split in two halves, a cell
moves only if both halves point the same way, and only as far as the less convinced half
says. A word seen once in one half then proves nothing, an absence in both halves counts
fully, and the damping can be small (alpha 2). Judged first on watched text and on the
probes, then one look at BLiMP dev. The line stays: 60.5 on dev or dropped.

**r5, result.** 677,263 weights, 7 passes in 15 minutes. Held-out 5.323 bits per kind
(kinds only 5.487), 7.29 bits per word (the exact-word 5-gram: 7.31). BLiMP dev 60.19
(look 11): +1.7 over kinds only, 0.3 under the line of 60.5. **Line not met.** As a
measurement: 59.9 after about 15 core-minutes and 60.2 after about 35, where the
transformer has 58.1 after 120 and 61.7 after 360. Ahead at equal compute in the first
hour, and flattening. My probes still do not move (adjective 0.63, far 0.23, holes 0.53).

**Why a learner of average prediction is slow at grammar: the exam looks at the tail.**
After "these big" the kinds model gives the singular kinds about a tenth of the guess.
For prediction that is nearly free: the plural, which is what comes, has 0.85 instead of
0.99, a loss of a fifth of a bit on a rare place. For a minimal pair it is everything: the
pair compares what came with what never comes, and a tenth against a hundredth is 3 bits.
Likelihood pays for the probability of what happens; grammar is the probability of what
does not happen. So neither the scaling rounds nor the network hurry to empty the tail.
Counting has a direct tool for it: a thing expected many times and never seen.

**Far words' vote, second version, result.** Two slots (the kind exactly two back; kinds
further back), the both-halves rule, alpha 2, share 0.25, best at round 5: watched text
5.3703 bits per kind (kinds alone 5.4868), held-out half 5.4379 (5.4866). Probes: adjective
0.65 (0.62), far agreement 0.26 (0.22), holes 0.485 (0.49). The probes did not move, so no
look at the exam was spent. Dropped, like the first version.

**The veto (`veto.py`, `tests/veto_test.py`), result.** A kind never seen after a context
loses the share the lower levels hand it, by exp(-kappa (expected - spare)), when it was
expected often. Five settings: held-out 5.492 to 5.559 bits per kind (kinds alone 5.487),
probes unchanged in all five (adjective 0.62, far 0.22 to 0.26). No look spent. Dropped.

**Why the veto can not fire, and a correction (`tests/veto_explain.py`).** I wrote above
that after "these big" a tenth of the guess leaks to the singular. For common nouns that is
wrong. After "look at these big" the kinds model gives the kind of "dogs" 0.559 and the kind
of "dog" 0.0055: 100 to 1, already. And the place is thin: the two-kind context was seen 95
times, "dogs" kind 28 times, "dog" kind once, expected about 3 each. An absence of something
expected 3 times proves nothing, so a veto has nothing to work with: at the levels where an
absence would be sure (one kind of context), the kinds are not absent. The probe is lost
elsewhere; the next check looks frame by frame.

**Where the adjective probe is lost (`tests/adj_parts.py`), 11:34 UTC.** 300 nouns, six
frames. Only 5 of 253 nouns have both numbers in one kind, so the kinds are not the problem.
The kinds model alone (no exact words) is right on 0.63 of the frames. A PRODUCT of two
counted guesses, the kind one back and the kind two back each guessing the next kind,
multiplied and scaled to one, with nothing else, is right on 0.77. It knows less than the
5-gram of kinds (two pair tables against chains of four) and wins on this probe.

Why: the two ways of putting evidence together fail differently where a context is rare.
The n-gram is a MIXTURE: a rare context hands its guess down to the shorter context, which
has forgotten the far word, and what the shorter context allows comes back up with a share.
A mixture can not say never. A product can: each word of the context votes, and one vote of
"never" is enough ("these" two back, against a singular noun). The transformer's last step
is a product too (scores add before the exponential). This also explains the failed veto and
the failed far vote: both were fitted so that the average guess matches the counts, and on
average the mixture is already right. The exam does not look at averages, it looks at ratios
in rare places (the tail note above).

**Exploration 3, written before its result: back off to a product (`product.py`).** One
change to the counting of kinds. When a context of m kinds falls back on its nearest m - 1,
the kind that was dropped keeps a vote: the guess handed up is multiplied by
ratio(dropped kind at its distance, next kind) ** w and scaled to one, where the ratio is
(seen + a) / (expected + a) from one pair table per distance. Sharper contexts still speak
first with their own counts. No training: three pair tables, counted in seconds. Judged
first on held-out bits per kind and on my probes, without the exam. If the probes move
clearly (adjective 0.75 or more) and the bits are no worse than 5.55, the last look at BLiMP
dev goes to it. The line stays the one of the other explorations: 60.5 on dev, or dropped.

**Exploration 3, what the probes say (`tests/product_test.py`, runs/product1 to 7).**
Kinds only: 5.4866 bits per kind on the held-out half, adjective probe 0.62, far agreement
0.22, holes 0.49.

| version | bits per kind | adjective | far | holes |
|---|---|---|---|---|
| plain pairs, two back only, full vote (w 1) | 5.515 | 0.75 | 0.11 | |
| plain pairs, up to four back, w 1 | 5.622 | 0.72 | 0.17 | |
| vote measured against the group of the nearest kind (16 groups), four back, w 1 | 5.542 | 0.71 | 0.32 | 0.49 |
| the same, up to eight back (beyond four the kinds only vote), w 1, far 0.5 | 5.556 | 0.71 | 0.33 | 0.49 |
| the same, w 0.8, far 0.4 | 5.484 | 0.70 | 0.30 | 0.49 |
| the same, w 0.5, far 0.25 | 5.427 | 0.69 | 0.27 | 0.49 |
| the same, w 0.4, far 0.3 (best prediction) | 5.421 | 0.67 | 0.26 | 0.50 |
| the voter is the far kind with the group of its left neighbour, w 0.5, far 0.25 | 5.423 | 0.66 | 0.25 | 0.51 |

What it shows. (1) A plain pair vote counts the same evidence twice ("the" two back votes
for "is" again after "the cabinet") and far agreement falls; measuring the vote against the
group of the nearest kind repairs that. (2) With no training at all, prediction improves by
0.066 bits per kind, as much as the fitted far vote (0.06, after minutes of scaling rounds),
and the agreement probes move, which the fitted far vote, the veto and the network never
did: adjective +5 to +9 points, far agreement +4 to +11. (3) Full votes are better for
grammar and worse for prediction, half votes the reverse: the tail again. (4) Holes do not
move, even when "know that" and "the bone that" vote apart: a hole needs three things at
once (the verb before, the "what", the missing object), and a product of pair votes has no
term for three.

My gate for the last look was adjective 0.75 or more with bits no worse than 5.55. Not met:
0.67 to 0.71. I spend the look anyway, because it is the last candidate of the night and
the look would otherwise go unused, and I say so here before the result. The setting is
chosen by prediction on held-out text, not by the probes: a 2, w 0.4, far 0.3, eight back.
The line is unchanged: 60.5 on BLiMP dev or dropped. Cost: the kinds model plus seven pair
tables counted in about a second.

**Exploration 3, result (look 12, 11:51 UTC).** Held-out 5.4206 bits per kind (kinds only
5.4866), 7.386 bits per word (7.452). BLiMP dev 58.99: +0.5 over kinds only, 1.5 under the
line. **Line not met.** The four families that test a determiner and a noun across an
adjective move by +0.01 to +0.06 (now 0.57 to 0.63), far less than my adjective probe
suggested; the largest changes are +0.06 (two island families) and -0.09 (one). As a
measurement: 2.4 seconds of counting on top of the kinds model buy 0.066 bits and half a
point, about what the fitted far vote bought in minutes. Across the four follow-ups the exam
has moved with prediction at a steady rate, about 10 points per bit per kind
(-0.06 bits: +0.7, -0.135: +1.35, -0.164: +1.7, -0.066: +0.5): nothing tried tonight moved
grammar apart from prediction.

**What the held-out numbers hide (`tests/alone_bits.py`), 11:57 UTC.** The transformer's
held-out bits per word are measured with 64 or more pieces of earlier text in sight, across
sentences. The counting models see four words back and the kinds stop at the sentence. On
the exam every sentence stands alone. Read one sentence at a time:

| | with the text before in sight | every sentence alone |
|---|---|---|
| kinds only | 7.452 | 7.464 |
| transformer (the saved state after about 6 of 6.5 hours; 3,000 sentences) | 6.499 | 6.970 |

So about half of the transformer's lead in prediction (0.47 of 0.95 bits) is reading across
sentences, which the exam never asks for. Read alone it leads by about 0.5 bits per word, and
by sentence length: 0.08 in sentences under five words (6.06 against 6.14), 0.34 at five to
nine words, 0.5 at ten to nineteen, 0.8 and more beyond twenty. What its hours buy, as far
as the exam can see, is the long sentence. Final numbers for the finished transformer are in
the next entry.

**A correction to my own summary.** "The exam moves only with prediction" is true inside the
kinds family (look 12 note) and false across families: the exact-word 5-gram predicts better
than kinds only (7.31 against 7.45 bits) and scores 5 points lower. Reading words through
kinds is worth those 5 points at a loss in prediction. The right statement: once words are
read through kinds, every further point came with a gain in prediction.

**How far back the transformer needs to look (`tests/context_bits.py`, `tests/context_gain.py`),
12:04 UTC.** Every held-out sentence read alone, each word guessed from at most K words
before it. The saved transformer after about 6 of its 6.5 hours, 1,500 sentences, 13,965
words (final numbers for the finished transformer in the next entry):

| | all words | words past the fifth of their sentence |
|---|---|---|
| kinds only (looks 4 words back) | 7.452 | 7.922 |
| product back-off (kinds up to 8 back vote), 400 sentences | 7.408 | 7.858 |
| transformer, 4 words in sight | 7.299 | 7.739 |
| transformer, 8 words in sight, 400 sentences | 7.149 | 7.481 |
| transformer, the whole sentence in sight | 7.005 | 7.213 |

(On the 400-sentence sample: 1 word 8.32, 2 words 7.70, 4 words 7.34, 8 words 7.15, whole
sentence 7.03; kinds only 7.47.)

Given the same four words, twelve core-hours of transformer lead ninety seconds of counting
by 0.15 bits per word. The rest of its lead inside the sentence (0.3 bits, 0.53 on the later
words) is looking further back, and it is not mostly grammar:

- 33% of that gain sits on the 13% of later words that already stood earlier in the same
  sentence, more than four words back (5.2 bits down to 3.9). A repeated word.
- 32% on content nouns (12.8 to 11.9 bits), 10% on adjectives and the like: words that go
  with earlier words.
- 13% on the closing mark (2.7 to 2.1 bits): whether the sentence opened as a question.
- Function words gain little (prepositions 0.16 bits, determiners 0.15).

All three can be counted (a cache, pairs of words, a vote from the opening word), and all
three are known since the early 1990s (Kuhn and De Mori 1990; Lau, Rosenfeld and Roukos
1993). I did not build them: they would move prediction, and nothing in them touches the
places where the exam is lost.

**How far counting gets on prediction when it may look back too (`tests/cache_bits.py`),
12:07 UTC.** Not an exam matter: on the exam every sentence stands alone. A cache inside the
kind (Kuhn and De Mori 1990): the next kind is guessed as before, and inside the kind a word
said in the last N words gets a share, (times the word was said) / (times its kind was
said). One mixing number per coarse group of kinds, 16 numbers, set by counting on the first
half of the held-out text and judged on the second half. Bits per word, text in sight:

| | second half of the held-out text |
|---|---|
| kinds only | 7.422 |
| kinds only + cache of the last 50 / 200 / 1000 / 5000 words | 7.227 / 7.177 / 7.169 / 7.212 |
| kinds only + cache of the sentence so far | 7.369 |
| product back-off | 7.356 |
| product back-off + cache of the last 1000 words | 7.103 |
| transformer, 64 to 128 pieces in sight (whole held-out text, near the end of training) | 6.50 |

A quarter of a bit for two seconds of counting, about half of what the transformer gets from
reading across sentences. Counting with kinds, the product and the cache stands at 7.10; the
transformer passes that after about 105 of its 390 minutes (210 core-minutes against about
1.7), and ends 0.6 bits lower.

## The transformer's final numbers and the win line (12:40 UTC)

25,119 steps in 405.5 minutes on 2 cores (811 core-minutes), 8.6 passes over the text.
Held-out 6.485 bits per word. BLiMP dev 63.81. **BLiMP test, scored once: 63.83**
(`runs/gpt_main_blimp_test.json`). Fold scored 58.77 there: **the win line is not met**, by
5.1 points.

| contestant | BLiMP test | BLiMP dev | held-out bits per word | processor time |
|---|---|---|---|---|
| 5-gram | 53.53 | 53.59 | 7.31 | 0.2 core-minutes |
| Fold with folding off (kinds only) | 58.56 | 58.51 | 7.45 | 1.5 |
| Fold | 58.77 | 59.02 | 7.41 | 15 |
| transformer | 63.83 | 63.81 | 6.49 | 811 |

**Family by family (`tests/compare_families.py`).** On dev the transformer is more than 5
points ahead of kinds only in 29 families (+6.2 points of the mean), more than 5 behind in 6
(-1.1), within 5 in 32. Largest leads: anaphor number agreement +35, ellipsis +30, the four
families of a determiner and a noun across an adjective +19 to +29 (1.4 points of the mean
together), words like "ever" and "any" +14 to +24, reflexives +9 to +18. Largest deficits:
left-branch echo questions -26, irregular determiner-noun agreement -12, wh islands -10.
Families below 45%: transformer 13, kinds only 23 (below 30%: 3 and 4). It still loses
"what ... described ." against "that ... described ." at long distance 94% of the time.

**The finished transformer on my probes (`tests/gpt_probe.py`).** near 0.97, adjective
0.88, far agreement 0.52, holes 0.635 (kinds only: 0.91, 0.62, 0.22, 0.49). Its far
agreement is lopsided: right 74 to 92% of the time when the head noun is plural, 17 to 35%
when the head is singular and a plural noun stands near. It follows the plural, not the
head.

**The finished transformer, how far back it looks (`tests/alone_bits.py`,
`tests/context_bits.py`, `tests/context_gain.py`).** With the text before in sight 6.485
bits per word; every sentence alone 6.989 (all 21,870 held-out sentences; kinds only
7.464). By sentence length, alone: under five words 6.14 against 6.14 for kinds only; five
to nine 6.01 against 6.41; ten to fourteen 6.55 against 7.07; fifteen to nineteen 7.42
against 7.96; twenty to twenty-four 7.93 against 8.47. On 1,500 sentences: one word in
sight 8.316, two 7.653, four 7.289, eight 7.099, the whole sentence 6.993; kinds only 7.452.
Of the gain beyond four words, 32% sits on words already said earlier in the sentence
(13% of the later words), 32% on content nouns, 12% on the closing mark.

## Where the night ends

- Fold: kill line 2 not met (+0.2 for folding against 2). Dropped.
- Kinds only is a class-based n-gram: 58.6 in 90 seconds, a score the transformer reaches
  after about two core-hours.
- Four follow-ups on kinds only, none at the line of 60.5: far vote 59.2, veto (no look),
  product back-off 59.0, learned correction 59.9 and 60.2.
- What the transformer's 13.5 core-hours buy over counting: half of its lead in prediction
  is reading across sentences; on the same four words it leads by 0.16 bits per word; on the
  exam its 5.3 points are spread over 29 families, with agreement across one adjective the
  largest block.
- All 12 looks at the dev half are used, and the test half was scored once per contestant.


## After the end: a chain of ratios (exploration 5, no exam look)

**Plan, written before the first run (12:50 UTC).** The product back-off (exploration 3)
was half a product: Kneser-Ney mixing stayed underneath, and the votes sat on top. Full
votes were good for the probes and bad for prediction. The question: does counting by
products all the way down give both? One rule at every level:

    ratio = (seen + a * prior) / (expected + a)

seen = how often kind k came after this context; expected = sightings of the context times
the guess of the shorter context; prior = the pair vote of the kind that the longer context
adds, measured against the coarse group of the nearest kind (the same rule with prior 1,
raised to a weight). Context never seen: the prior votes. Expected often, never seen: the
ratio falls toward zero. Kinds five to eight back only vote. Each level is scaled to sum to
one. Nothing is trained; `ratio.py`, 2.7 s of counting on top of the kinds.

No look at the exam is left, so it is judged on held-out bits and the probes only. What
would count as worth a note to João: bits no worse than kinds only AND the adjective probe
at 0.75 or more.

**Result (`tests/ratio_test.py`, `tests/ratio_tune.py`, `tests/ratio_bits.py`).** Half of
it came. Bits per kind on the second half of the held-out text, with the probes:

| setting (a, a of the pairs, weight two back, three and four back, five to eight) | bits per kind | near | adj | far | holes |
|---|---|---|---|---|---|
| kinds only (Kneser-Ney) | 5.487 | 0.91 | 0.62 | 0.22 | 0.49 |
| product back-off as looked at | 5.421 | | 0.67 | 0.26 | |
| chain, no votes (2, 2, 0, 0, 0) | 5.452 | 0.87 | 0.54 | 0.19 | 0.50 |
| chain, first guess (2, 2, 1, 0.5, 0.3) | 5.362 | 0.87 | 0.67 | 0.21 | 0.51 |
| chain, best on the first half (2, 2, 0.5, 0.3, 0.3) | 5.346 | 0.88 | 0.62 | 0.21 | 0.51 |
| chain, full votes (2, 2, 1, 1, 0.5) | 5.472 | 0.87 | 0.66 | 0.31 | 0.49 |
| chain, full votes to eight back (2, 2, 1, 1, 1) | 5.626 | 0.87 | 0.66 | 0.32 | 0.50 |

The settings were picked on the first half of the held-out text (83 settings, flat near the
best: 5.325 to 5.331 on the first half for the twelve best) and reported on the second.

In bits per word, whole held-out text: kinds only 7.452, product back-off 7.386, chain of
ratios 7.312 (the exact-word 5-gram: 7.31). Every sentence read alone: 7.325 (kinds only
7.464, the transformer 6.989). With the cache inside the kind (last 1,000 words), second
half: 7.028 (kinds only 7.169); first half 7.090, so about 7.06 on the whole text. The
transformer's curve passes 7.06 after about 114 of its 405 minutes, 229 core-minutes;
kinds, chain and cache together are about 1.6 core-minutes. In prediction, counting now
matches the transformer's first 3.8 core-hours, a ratio near 140; at 7.45 it was near 80.
The transformer then goes on to 6.49.

**What it says.**
- Products all the way down predict better than the mixture: the chain with no votes at
  all already beats Kneser-Ney on kinds (5.452 against 5.487), and the votes add 0.11 more.
- The grammar did not come. The setting that predicts best leaves every probe where kinds
  only left it (adj 0.62, far 0.21). Full votes lift far agreement to 0.31 and the
  adjective probe to 0.66 and cost 0.13 to 0.28 bits per kind. The line for a note (adj
  0.75 with bits no worse) is not met.
- The votes want weights well under one for prediction (0.5, 0.3, 0.3): far kinds say
  overlapping things, and a plain product counts them twice. A fit that removes the
  overlap is iterative scaling, which exploration 1 (`far.py`) did, for 59.2.
- Prediction improved by 0.14 bits per word and the probes stood still. With the
  exact-word 5-gram (better prediction than kinds only, 5 points lower on the exam) it is
  the second case tonight where a different kind of evidence moves bits without moving
  grammar. Inside the mixture family the two had moved together. The verdict of the night
  is unchanged, and no exam was looked at.
- Relatives I know of: (seen + a) / (expected + a) is the gamma-Poisson shrinker
  (DuMouchel 1999); correcting a lower-order model by ratios of seen to expected counts is
  minimum discrimination information adaptation (Della Pietra et al. 1992) and one pass of
  iterative scaling for a maximum entropy model (Rosenfeld 1996); Model M (Chen 2009) is
  the trained version over kinds. Nothing here is new as a method.

## After the end: the far word chooses the class (exploration 6, no exam look)

**Plan, written before the first run (13:25 UTC).** Why the veto failed and why the chain
leaves the adjective probe at 0.62: after "these big" each single kind of noun was expected
a fraction of a time and seen zero times, so its absence proves nothing. There are about a
hundred kinds of nouns. But the CLASS "kinds that come after these, those, two, many" was
expected many times after "these big" and, if it is a singular class, seen almost never.
Counting backs off on the context side (drop the far word). This backs off on the side of
the next word instead: keep the long context, and ask it only for a coarse class.

In the chain, at every context length, the same rule first corrects classes of the next
kind (16 classes, then 64; all kinds of a class share the ratio), then single kinds:

    ratio of a class = (seen in the class + a) / (sightings of the context * mass the guess gives the class + a)

The classes group kinds by what comes one and two words BEFORE them (the existing groups,
used on the context side, are by what comes after). `ratio.py`, option `pool`.

Line, set now: adjective probe at 0.75 or more, with held-out bits per kind no worse than
the chain without classes at the same settings (5.346). Met: a note to João, and the offer
of a 13th look as his call. Not met: logged, and the night ends here.

**Result (13:28 UTC; `tests/ratio_test.py` with classes, `tests/ratio_trace.py`,
`tests/ratio_adj.py`). Line not met: the adjective probe reaches 0.69, not 0.75.**
Same settings of the chain (2, 2, 0.5, 0.3, 0.3), second half of the held-out text:

| classes of the next kind | a | bits per kind | near | adj | far | holes |
|---|---|---|---|---|---|---|
| none | 2 | 5.346 | 0.88 | 0.62 | 0.21 | 0.51 |
| 16 | 2 | 5.340 | 0.89 | 0.62 | 0.24 | 0.51 |
| 32 | 2 | 5.345 | 0.87 | 0.68 | 0.23 | 0.50 |
| 64 | 2 | 5.347 | 0.85 | 0.69 | 0.27 | 0.50 |
| 64 | 3 | 5.334 | 0.86 | 0.68 | 0.25 | 0.51 |
| 64 | 4 | 5.332 | 0.87 | 0.66 | 0.23 | 0.51 |
| 100 | 2 | 5.350 | 0.85 | 0.68 | 0.27 | 0.51 |
| 16 then 64 | 2 | 5.375 | 0.87 | 0.69 | 0.27 | 0.50 |
| 16 then 64, full votes | 2 | 5.528 | 0.89 | 0.71 | 0.35 | 0.50 |

- The mechanism does what the plan said. Trace of "look at these big dogs / dog": before the
  step the chain prefers "dog" 0.63 to 1; the class step two back sees the plural class 100
  times where 20 were expected and the singular class 11 times where 58 were expected, and
  the preference turns to 14 to 1 for "dogs", then 57 to 1 after the kind step. The 16
  classes do not separate singular from plural nouns; the 64 do.
- It costs nothing in prediction with 64 classes (5.347 against 5.346, and 5.334 with a 3),
  and lifts the adjective probe from 0.62 to 0.68 or 0.69 and far agreement from 0.21 to
  0.25 or 0.27. Half a step again, not the step.
- Where the rest is lost (`tests/ratio_adj.py`): the kind part alone is now right 0.735 of
  the time (kinds only 0.630; the product of two pair tables 0.771). The word part is right
  0.46 of the time and is the same in every model of the night. "look at these red dogs /
  dog": kind part +7.2 bits, word part -8.0, because "red dog" is a common pair and "dogs"
  is a small share of a kind of 1,056 plural nouns. The far word's vote reaches the kind;
  it is outweighed by what the neighbouring exact word says.
- The 11 singular sightings after "these little/big" are real text: "these little baby
  ...", "these little play ...". The noun after an adjective is not always the head. What
  is never seen is the full stop after it. So the missing knowledge is not "these wants a
  plural next" but "these is still waiting for its plural": a far word opens something that
  a later word closes, and the model has no place to keep that.

## The last hour: a test I did not run, and a count instead (13:32 UTC)

The trace suggested one more step: let a far word be described by its own neighbour before
it votes ("that" after a verb is not "that" after a noun), the first step of depth. Before
building it I counted what it could find (`tests/hole_counts.py`, training text, no model).
The frame of my holes probe is "i know what the dog found ." against "i know that the dog
found .".

| in the 9.8M training words | places | then a full stop | then a question mark |
|---|---|---|---|
| what, and a verb like "found" three places later | 396 | 4.5% | 24.7% |
| that, and a verb like "found" three places later | 760 | 6.6% | 3.3% |
| a verb like "know", what, a verb like "found" three later | 30 | 3.3% (one place) | 13.3% |
| a verb like "know", that, a verb like "found" three later | 26 | 0% | 3.8% |

- In the form the exam asks for, the hole is almost not in the text: 30 places against 26,
  and one full stop against none. A full stop is even a little MORE common after "that ...
  found" (relative clauses: "the bone that the dog found .") than after "what ... found"
  (which mostly ends in a question mark).
- With "." and "?" taken as one thing, "what" is followed by the end 29% of the time and
  "that" 10%: about 1.6 bits. The kinds model prefers "that" by 6.3 bits. So even the right
  abstraction gives a quarter of what the pair needs, at this amount of text.
- This is why no method moved the holes tonight, and why the transformer is at 0.64 on
  them after 13.5 core-hours. It is not a matter of the counting rule. I did not build the
  seventh exploration: its best case is those 1.6 bits.

What the last three hours add to "where the night ends":
- Counting by products predicts better (7.45 to 7.31 bits per word in 3 seconds) and does
  not move grammar.
- Backing off on the side of the next word (classes) moves agreement across an adjective
  from 0.62 to 0.69 at no cost. The far word's vote reaches the kind (kind part 0.74); the
  exact neighbour outweighs it, and the true rule is about a head that may come later.
- Holes are not learnable from this text by any reader of surface counts.
- The one thing left on the table for a new idea is narrower than at 12:49: a place to keep
  what a word has opened until another word closes it. Nothing tonight had one.

**Two checks behind the last statements (13:36 UTC).**
- "these" + a word like "big" + a kind of the singular class: 11 places in the training
  text, none followed by a sentence end, and every one has its plural head one or two words
  later ("these big girl pants .", "these little baby ones .", "these damn cookie crumbs
  ."). With a kind of the plural class: 100 places, 43 followed by a sentence end. For any
  kind in the group of "big": 19 and 0 against 208 and 99. The text obeys the rule without
  exception; it is the rule "the next word is plural" that is wrong.
- Letting the votes see the nearest kind in 64 groups instead of 16 (so that a far "these"
  could veto a full stop after a singular noun): adjective probe 0.66 to 0.67, bits 5.340
  to 5.358. Nothing. The tests of the night end here.

## One more after all: the chain on the folded stack (exploration 7, no exam look)

**Why I reopened (13:40 UTC).** I had written in the write-up that no model of the night
has a place to keep what a word has opened. That is wrong: Fold's stack is such a place.
With the frozen folds, "look at these little baby" leaves the stack as [put | these |
baby], so "these" sits right under the top until its head arrives. What Fold did not have
was a way to use it: it counted on the stack with a mixture, which cannot say "never", and
single kinds are seen too rarely there. The chain of ratios can say never, and its classes
give it enough sightings. The three parts were built on the same night and never run
together. That is one run, so I am making it.

**Plan.** `ratio2.py`: the same chain (one rule, classes of the next kind first), reading
its context from a matrix of items instead of the plain words. Reading 1: the plain words
(control, same reach). Reading 2: the top five items of the folded stack, with the frozen
rule table of the final exam (`final/fold_final.npz`); four exact levels, the fifth item
votes. Settings as chosen before (3, 2, 0.5, 0.3, 0.3, 64 classes), no new tuning.

**Line, set now:** on the folded stack the adjective probe reaches 0.75 or far agreement
0.45, with bits per kind no worse than the control. Met: a note to João with the offer of
a look at the exam as his call. Not met: the three parts do not add up to more than their
half steps, and that goes into the write-up as tested. Hard stop for building: 14:40 UTC.

**Result (13:45 UTC; `ratio2.py`, `tests/stack_chain.py`). Line not met.** Second half of
the held-out text, settings (3, 2, 0.5, 0.3, 0.3), 64 classes:

| reading | bits per kind | near | adj | far | holes |
|---|---|---|---|---|---|
| plain words, eight back (same as `ratio.py`) | 5.334 | 0.86 | 0.68 | 0.25 | 0.51 |
| plain words, five back (control) | 5.349 | 0.86 | 0.68 | 0.24 | 0.51 |
| folded stack, top five items | 5.705 | 0.83 | 0.62 | 0.41 | 0.51 |
| plain words, and the top three stack items vote, weight 0.25 | 5.348 | 0.86 | 0.68 | 0.26 | 0.51 |
| the same, weight 0.5 | 5.396 | 0.87 | 0.68 | 0.33 | 0.51 |
| the same, weight 1 | 5.578 | 0.86 | 0.66 | 0.38 | 0.50 |

- On the stack alone far agreement is 0.41, the highest of any counting model tonight (the
  transformer: 0.52), and prediction is 0.36 bits per kind worse, because a fold hides the
  last plain words. Frame by frame it is not agreement: "the {p} behind the old {s2} have
  been here" 0.94 and its mirror 0.03; "the {s} that the {p2} like is here" 1.00 and its
  mirror 0.24; the other two pairs 0.17 and 0.21, 0.16 and 0.42.
- With the plain words predicting and the stack voting, the usual trade: 0.33 for 0.06
  bits, 0.38 for 0.24 bits. No weight gives far agreement without paying in prediction, and
  none reaches 0.45.
- So the stack (a place), the product (a way to say never) and the classes (enough
  sightings) together are still half a step. I can no longer name one missing part. The
  sentence "nothing tonight had a place to keep what a word has opened" above was wrong and
  is corrected in the write-up.
- Run note: I started this run while another model was being built, against my own rule;
  the out-of-memory killer took it, and I ran it again alone.

The tests of the night end here (13:46 UTC).

## After João's question: can counting spend compute on more text? (14:56 UTC)

João, 14:53: "Are you sure there's no way to use more compute on counting?" I am not. I
wrote that counting stops turning compute into score, and what I measured is narrower: the
seven ways I tried did not pay, all at equal text. More text was never tried past 9.8M
words, and it is the one axis where counting did scale (53.9, 56.7, 58.5 on 1M, 3M, 9.8M).
Counting is cheap per word, so at equal compute it can read far more text than a
transformer can train on.

**Rules of this test, written before any run.**
- Model: kinds only, exactly as frozen for the final exam (`python fold.py --fold off`,
  399 kinds). Nothing is tuned on the larger text.
- Text (`FOLD_STREAM=big`): the same first 10M words, then the rest of the same Wikipedia
  sample appended (wikipedia1 from where it was cut, wikipedia2, wikipedia3; 44.6M
  words in all). It is all the text this machine can reach. The share of child-directed
  speech falls from a half to about a sixth at 30M words, so "more text" here is also
  "other text".
- Sizes: 9.8M on the new stream (a check: word ids and the held-out tail differ, the score
  should be 58.5 within a point), then 30M. More if memory allows.
- Score: the open half of the exam, one look per size. These are looks 13 and 14 at that
  half. They choose nothing, and the Fold verdict cannot change. The hidden half stays
  untouched.
- Line: 60.5 or more at 30M (2 points over 58.5, beyond the noise of about a point): more
  text is a real way to spend compute on counting, and the next step is 100M words or more
  on a pod with open internet. Under 59.5: it has levelled off. Between: still rising,
  more slowly.
- Reported with it: the processor time of each size, and the transformer's score at the
  same processor time from its curve. The transformer was trained on 10M words only; a
  fair equal-compute race would give it more text too, which this test does not do.

**João, 14:58: "You have right there 3 ways. Try all of them." Rules for the other two,
written before their runs (15:02 UTC).**
- Many counters together (`tests/many.py`): the kinds-only model with 400, 200, 800, 100,
  300 and 600 kinds, added in that order (fixed now, so that no subset is chosen by its
  score). Combined two ways, both reported: the average of the guesses word by word (a
  mixture) and the average of their logs (a product). Line: the six together at 60.5 or
  more on the open half. Cost: the sum of their processor times.
- Fitting by many rounds of counting: the far-vote fit as looked at (`far.py --alpha 30`,
  12 rounds, 59.2, 5.426 bits per kind) with four times the rounds (48). Line: 60.5.
  What I already have against it: with the weaker brake (alpha 5) held-out bits were best
  after round 3 and got worse every round after, while bits on the counted text kept
  falling.
- These are more looks at the open half (each size, each set of counters, the long fit).
  None of them picks a setting, and the hidden half stays untouched.

**Result, more text (15:06 UTC).** Kinds only, frozen settings, open half of the exam:

| words counted | stream | exam, open half | far-agreement probe | processor time |
|---|---|---|---|---|
| 1M | the 10M mix | 53.9 | | under a minute |
| 3M | the 10M mix | 56.7 | | under a minute |
| 9.8M | the 10M mix | 58.5 | 0.22 | 1.5 core-minutes |
| 9.8M | new stream (check) | 58.0 | 0.19 | 1.8 core-minutes |
| 30M | new stream | 59.9 | 0.37 | 4.0 core-minutes |

- Line (60.5 at 30M) not met: 59.85. It is in the band "still rising, more slowly", and
  against the check on the same stream (57.98) the tripling is worth 1.9 points, the same
  as the tripling before it (1.8). Against the old 58.5 it is 1.3. With a noise of about a
  point per run I cannot tell 1.3 from 1.9. It has not levelled off.
- The far-agreement probe moved more than with any counting trick of the night: 0.19 to
  0.37 (the stack: 0.41 with much worse prediction; the transformer: 0.52).
- All 44.4M words: stopped after 10 minutes with no result. With its tables capped at the
  size that 15 GB holds, the table of kind counts fills up. 30M is the largest point this
  machine gives. (And 44M is only 0.36 of a tripling past 30M: about half a point at the
  measured slope, inside the noise.)
- Against the transformer's curve: it reaches 59.9 on the open half after about 205 of its
  811 core-minutes (between its checkpoints at 120 and 360), so 4 core-minutes of counting
  on 30M words stand against about 50 times that in training on 10M words. The transformer
  was not given the extra text, so this is not an equal-text comparison and not yet a fair
  equal-compute one either.

**Result, many counters together (15:22 UTC).** Open half of the exam, 9.8M words:

| counters (kinds) | exam, mixture | exam, product | bits per word (mixture) |
|---|---|---|---|
| 399 alone (the frozen one) | 58.5 | | 7.452 |
| 199 alone | 59.5 | | 7.514 |
| 299 alone | 59.4 | | 7.477 |
| 99 alone | 58.6 | | 7.619 |
| 599 alone | 57.8 | | 7.431 |
| 799 alone | 57.4 | | 7.421 |
| 400 + 200 | 59.8 | 59.3 | 7.364 |
| + 800 | 59.5 | 58.9 | 7.291 |
| + 100 | 59.6 | 59.4 | 7.270 |
| + 300 | 59.9 | 59.6 | 7.263 |
| + 600 (all six) | 59.9 | 59.4 | 7.250 |

- Line (60.5 for the six) not met: 59.9. That is 1.4 over the frozen model and 0.4 over
  the best single one. The exam is flat after the second counter (59.8, 59.5, 59.6, 59.9,
  59.9).
- Prediction does keep improving, by less each time: 7.452, 7.364, 7.291, 7.270, 7.263,
  7.250 bits per word. Once more the bits move and the exam does not.
- Here the mixture beats the product on the exam (59.9 against 59.4).
- Cost: about 11 core-minutes for the six with their sorting (three sortings were on disk,
  so the script's own 5.5 leaves theirs out). The transformer at 11 core-minutes is at a
  coin flip.

**One more rule, written before its run (15:24 UTC): the two ways that helped, together.**
Counters with 400, 200, 300 and 100 kinds, each on 30M words of the new stream, mixed word
by word, added in that order. The four with the fewest kinds, because fewer kinds were
better for grammar all night and again today, and because the two largest are the slowest;
that choice has seen the open half, so it is not a clean one. Line: 60.5 for the four.

**Result, fitting by many rounds of counting (15:28 UTC).** `far.py --alpha 30 --rounds 48`:
the fit stopped itself after round 11. Its rule, written last night, is to stop when the
places it only watches (one in five, never counted) stop being guessed better, and to keep
the best round. Bits per kind where watched: 5.487, 5.434, 5.407, 5.391, 5.380, 5.373,
5.368, 5.365, 5.363, 5.362, 5.361, then 5.361 again and up. On the counted places the bits
keep falling (5.476 to 4.942), which is the fit learning its own text by heart.
- Open half of the exam: 59.5 (59.2 at look 9 with the same settings; the difference is
  inside the noise). Line 60.5 not met. 4.3 core-minutes for the fit, 5.5 in all.
- More rounds are not there to be spent: after about ten the text says stop. More compute
  in this way would have to be more kinds of votes, not more rounds.

**Result, the two that helped together (15:36 UTC).** Counters on 30M words of the new
stream, open half of the exam (`final/many_big_score.txt`, `final/many_big_combine.txt`):

| counters (kinds), each on 30M words | exam, mixture | exam, product | core-minutes with sorting |
|---|---|---|---|
| 399 alone | 59.85 | | 4.0 |
| 199 alone | 60.63 | | 2.1 |
| 299 alone | 60.52 | | 2.9 |
| 99 alone | 59.04 | | 1.5 |
| 400 + 200 | 61.02 | 61.05 | 6.1 |
| + 300 | 61.25 | 61.26 | 9.0 |
| + 100 (the four) | 60.82 | 61.02 | 10.5 |

- Line (60.5 for the four) met: 60.8 as a mixture, 61.0 as a product. It is the first line
  after the verdict that anything met, and it is met by little: the open half has about
  33,500 pairs, so one score carries about 0.3 points of sampling error, and differences
  under a point between runs were noise all night. The fourth counter (99 kinds) took 0.4
  back; three counters stand at 61.25. Two single counters (199 and 299 kinds) pass the
  line alone at 30M words. None passed it at 9.8M.
- Cost: the script's own figures (3.1, 6.0, 7.5) leave out the sorting of the 400-kind
  model, which was on disk; with it (4.0 for that model, measured at 15:06) the three cost
  9.0 core-minutes and the four 10.5.
- Against the transformer's curve on the open half (trained on the 9.8M words: 50.5 at 20
  core-minutes, 58.1 at 120, 61.7 at 360, 63.8 at 811): it reaches 61.25 at about 314
  core-minutes, read between its points on a log scale. So three counters on 30M words
  score at 9 core-minutes what the transformer scores at about 314, a factor of about 35.
  The transformer's end, 63.8, is still 2.6 points ahead.
- What this comparison is not: (1) equal text. The counters read three times the words, and
  the extra 20M are Wikipedia only. The transformer was not given them; given them at 10
  core-minutes it would still be at a coin flip, and what they would do for it at 300 or
  800 is not measured. (2) A clean look. The choice of the four fewest-kinds counters had
  seen the open half; the hidden half was not touched. (3) A new method. Several class
  n-grams with different class counts, mixed, on more text, is 1990s practice.
- The bits per word in these two logs (8.03 to 8.33) are on the new stream's held-out tail,
  which is Wikipedia only; they do not compare with 7.45 on the frozen stream.

**The three ways, in one place.** Line 60.5 on the open half for each, written first.

| way to spend more compute on counting | open half of the exam | core-minutes | line |
|---|---|---|---|
| the frozen counter, 9.8M words | 58.5 | 1.5 | |
| more text: 30M words | 59.85 | 4.0 | not met |
| many counters: six on 9.8M words | 59.9 | 11 | not met |
| many rounds of fitting: 48 allowed, 11 used | 59.5 | 5.5 | not met |
| more text and several counters: three on 30M words | 61.25 | 9.0 | met (four: 60.8) |
| transformer on 9.8M words, for scale | 58.1 / 61.7 / 63.8 | 120 / 360 / 811 | |

So the answer to João's question (14:53) is the opposite of what I wrote in the write-up
at noon ("I found no way"): counting does turn more compute into score. The way is text.
Each tripling of the words has given points (2.8 from 1M to 3M, 1.8 to 9.8M, 1.2 to 1.9
to 30M): still rising at 30M, a little more slowly each time. A second and third counter
add about a point more. Rounds of fitting do not spend
anything. What stops it here is this machine: 44.6M words are all the text it can reach,
and the count table as built holds 30M in 15 GB (the 44.4M run filled its table and gave
no result). Whether the slope holds at 100M words and beyond is not known.

## The race on one pod: judged by total cost (set up 16:03 to 16:30 UTC, not yet run)

João, 16:03: "why are you trying so much to skip this idea? ... why do you consider 'reading
the same amount of tokens' as the fair comparison point, instead of 'taking the same amount
of compute'?" He is right, and I had it wrong twice: an old method is not a reason to drop
it if it wins on cost, and text is nearly free while compute is not. At 16:13 he settled the
unit: "obviously the fair unit is total cost".

That cuts both ways. My "35 times" is in processor core-minutes, where a transformer is at
its slowest, and my counting code does not use a graphics card. So the next test is the
same pod for both sides, cost = price times minutes. Rules, lines and what I expect are in
`RACE.md`, written at 16:12 and amended at 16:21, before any run. I expect counting to be
behind there.

Built for it:
- `gpt.py` trains on a graphics card (the text sits on the card, mixed precision), the clock
  stops during exams, and the exam is scored in batches (`blimp_fast`). On last night's
  saved weights the batched exam gives 0.6381, the logged score, with no family differing.
- `data.py`, `FOLD_STREAM=pod`: the 44.6M words in the same order, then English Wikipedia
  (dump 20231101 from its second file on), built word by word. Checked on a made-up file of
  the dump's shape: the first 44.6M words and line starts are identical to the big stream.
- `fold.py`: the kinds' own table now grows with the text. It was 75% full at 30M words and
  would have overflowed at 100M. The 30M score is unchanged by this (0.5985, 8.2256 bits).
  One counter on 100M words needs about 42 GB.
- `pod/race.py`, `pod/go.sh`, `pod/status.sh`: both sides, every stage kept, one table with
  cost. Run end to end here at toy size (3M words, a fraction of a minute of training on
  the processor). What could not be tested here: the graphics card and the download.

**Where a counter's minutes go, for the step after the race (16:40 UTC, nothing built).** At
30M words with 400 kinds on this machine, one core: sorting the words into kinds takes 163 s
(8 sweeps of 19 s over the 60,384 words seen 10 times or more), counting 51 to 62 s. Three
ways to make it faster: the sweeps in parallel on the pod's idle cores; the sweep on the
card (one sweep is about 10^10 logarithms, which a card does in seconds); counting by
sorting on the card instead of filling hash tables. Which of them matters is for the race
to say: how many minutes the transformer needs on the card to pass 61, and whether point B
shows that text still pays.

## The fast counter (17:03 UTC on): João's order, before any race

João, 17:03: he does not want the race with the processor counter. "Just make it perfect",
on the card, the cores or both, "as long as it's the fastest, best version possible", and
then run both. So the race of `RACE.md` has not run, and will run with the counter below.

**Counting by sorting (`fast.py`).** fold.py counts one word at a time into a hash table.
A whole level can be counted at once: sort the keys of all its sightings, and a count is the
length of a run of equal keys. The Kneser-Ney rule becomes "the sightings of level n are the
first sightings of level n + 1". Written in torch, so the same code runs on a graphics card
or a processor. The tables come out sorted with no empty slots (28 bytes per key in place of
28 bytes per slot at half fill), and `kn.find` reads them through a small index of leading
bits, so every scoring function is unchanged. `python fast.py check N C` compares with
fold.py: at 1M and 9.8M words all three tables, the counts of counts and the scores of 200k
held-out words are identical to the last bit. On this machine (no card) it is no faster
than the hash table (16.5 s against about 17 s at 9.8M words). The card is where it should
pay, and that is not measured yet.

**Sorting words into kinds (`kinds.py`).** This was three quarters of a counter's time.
1. A cheap first look (two matrix products) names the 64 likeliest kinds for each word, and
   the exact change is worked out only for those. 9.8M words, one core: 18 s for 1.7973 bits
   of company, against 72 s for 1.7969 with every kind tried.
2. On all cores (`sweep_all`): each word's best kind is worked out without touching the
   tables, many words at once, then the moves are made one at a time, each only if it still
   helps. The measure cannot go down. It needs more sweeps than the one-at-a-time sweep (16
   for 8), and they are cheap.
3. After the first two sweeps only 16 kinds per word are tried.
At 30M words, 400 kinds, 4 cores: 1.6419 bits of company in 24 s. The frozen way: 1.6419 in
163 s on one core.

Tried and dropped: sorting on a part of the text first and starting from that on the whole
(3M, 9.8M, then 30M words). No faster (23 s) and worse (1.633 bits against 1.642): the words
that are new at each step start from the rare-word rule, which is a poorer start than the
first guess.

**One table for all counters, the exam in one go.** The exact-word table does not depend on
the kinds, so three counters share one (`fast.Words`). The exam is scored as one text on all
cores (`tests/fast_exam.py`: the same as `fold.blimp` in every paradigm, and the held-out
bits are the same).

**End to end, no card (`python fast.py run 9800024 400,200,300`).** Three counters on 9.8M
words in 64 s by the clock on 4 cores, of which 39 s is sorting into kinds on one core each.
Held-out text 7.3351 bits per word together (the old way: 7.3361), exam 59.94 (the old way:
60.08; a point is noise). The old way took about 270 core-seconds for the same three.

**One process, torch for everything around the sweeps (`kinds_fast.py`, 17:40 UTC).** The
neighbour counts, the word pictures (a low-rank SVD), the first guess (k-means in torch),
the candidate kinds and the rare-word rule are worked out once or as matrix products and
shared by the three counters. The rare-word rule gives exactly the kinds of `kinds.py`
(`tests/kinds_fast_rare.py`: 0 differ). 30M words, 4 cores, no card: three counters in 148 s
by the clock (exact words 25 s, neighbours 4 s, sorting 17 + 10 + 13 s, counting with kinds
28 + 24 + 27 s). The old way took about 540 core-seconds.

**Is it the same counter? Three first guesses at 30M words.** The first guess is not
sklearn's any more, so the sorting ends in a different local best. Exam, open half, three
counters together: 60.77, 61.16, 60.80 (old: 61.25). Bits per word: 8.0696, 8.0782, 8.0717
(old: 8.0685). So the fast counter is within the spread of its own first guesses of the old
one on the text measure, and a third of a point under it on the exam on average. Tried to
close the gap with sweep settings (64 candidates throughout, 32 sweeps, 128 candidates):
all end at 1.639 to 1.640 bits of company. The end point comes from the first guess.

**Scoring on the device (18:12 UTC).** `fast.Words`, `fast.Sums` and `fast.Kinds` keep
their sorted blocks per level on the device, and `fast.Counter.score` reads them with
`searchsorted`. The tables are never merged, packed or copied off the card. First draft
was off by 6e-7 bits on one word: a Python float times an int32 tensor is float32 in torch.
With doubles, `fast.py check` at 1M and 9.8M words: the same as fold.py to 12 places
(largest gap 4e-15 bits). 9.8M words, three counters, 4 cores, no card: 41 s by the clock,
exam 59.50, 7.3352 bits per word.

**Does a better first guess end better? No (18:20 UTC).** Eight first guesses at 30M words,
400 kinds. The first guess's own bits of company ran from 1.407 to 1.423, the end from
1.6391 to 1.6419, and the two do not go together (the best start ended at 1.6397, the best
end came from the second-worst start). Nor does the end measure order the exam: of the
three first guesses scored with all three counters, the one whose 400-kind sorting ended
lowest (1.6391) gave the best exam (61.16), the one that ended highest (1.6419) gave 60.80.
So picking the best of several first guesses buys
nothing, and the spread of about 0.4 points on the exam between first guesses is noise the
race has to report, not something to tune.

**First run on the pod's card (A40, 7.65 cores, 50 GB; 18:17 UTC).** `fast.py check` at 9.8M
and at 30M words (code of 17:59, before the scoring moved to the device): ALL THE SAME as
fold.py at both. On the card: exact words 1.6 s and 4.2 s, one counter's own counts 0.6 s
and 1.7 s (here on 4 cores: 8.4 s and 25 s, 3.9 s and about 27 s). Card memory at its
highest: 3.1 GB and 8.6 GB.

**The whole counter on the A40 (18:22 UTC).** `fast.py run 30000000 400,200,300`, twice:
23.9 s and 21.9 s by its clock, exam 60.95 and 61.31, 8.0724 and 8.0726 bits per word, card
memory 9.6 GB at its highest. Where the 21.9 s go (`tests/where_fast.py`): the search for
each word's best kind on the cores 11.5 s, rare words 2.9 s, neighbours 1.4 s, first guess
1.3 s, kinds after kinds 1.2 s, making the moves 1.0 s, likeliest kinds 0.7 s, exact words
0.6 s, sums 0.4 s. So the card's part is about 5 s and the processor's part about 17 s.
The 100M-word text was built on the pod in 37 s (one Wikipedia file, 94,506 articles).

**A fault in the transformer's tokenizer, found on the pod (18:33 UTC).** See `RACE.md`,
"18:35 UTC". On a text with thousands of rare characters the vocabulary filled with single
characters and the transformer read letter by letter. Three runs void, fixed, restarted.
What I should have checked before any run on new text: the pieces per word (4.3 was plain
to see in the first line of its log) and the size of the vocabulary.

**The search reads what it used to work out (18:34 UTC, `kinds.ready`, `kinds.gain_to`).**
The gain of moving a word into kind b needed, at every kind c the word touches, x log x of
two table entries before and after. The "before" values depend only on the table, so they
are kept in a table of their own, side by side with the entries (Q[b, c] = the two entries
and their x log x), made once per sweep and kept true by every move. Half the logarithms
and one place in memory in place of two. The gains are the same to the last bit, and the
kinds at 9.8M words (400, 200, 300 kinds) are exactly those of the code before. Here on 4
cores the search went from 6.3 s to about 5 s for the three counters; the upkeep costs the
moves 0.2 to 0.4 s. The endings part of the rare-word rule moved to the device as well
(same kinds, `tests/kinds_fast_rare.py`: 0 differ).

Not done, on purpose: fewer sweeps. At 30M words and 400 kinds, sweeps 9 to 16 raise the
measure from 1.6384 to 1.6393 and cost 2.3 s of 6 s; that gain is a third of the spread
between first guesses, which itself does not show on the exam. It would be a fair trade,
but it changes the kinds, and the rule written at 18:26 allows only changes that leave
them the same while the transformer's side is running.

## The race on the A40 (18:35 to 19:05 UTC): counting wins the first minute, the transformer the rest

Rules, every amendment, the void runs and the full result: `RACE.md`. Numbers and logs as
run: `runs/race_a40/`.

Counting: 61.32 at 30M words in 0.30 minutes (again 61.02 and 61.05), 62.11 at 100M words
in 0.69 minutes. Transformer on the 100M words: 52.42, 57.21, 60.53, 64.28, 66.19 after
0.22, 0.53, 1.05, 4.27 and 17.03 minutes. At counting's minutes the transformer has 54.02
and 58.49, so line 1 reads "ahead" at both points. Line 2 reads "still rising, more
slowly". The transformer passes counting's best after about two minutes (1.9 off its
finished runs, 2.3 by the 2-minute mark of its long run).

The counter after the day's work, on the A40 with 7.65 cores (`tests/where_fast.py`, after
the race): 17.4 s for three counters on 30M words and 40.7 s on 100M. The search for each
word's best kind is 7.8 s and 17.5 s of that (it was 11.5 s at 30M before the tables of
18:34), the moves 1.6 s and 3.9 s, rare words 1.2 s and 2.7 s (2.9 s at 30M before). Card
memory at its highest 7.2 GB and 22.1 GB by torch, 9.6 GB and 26.9 GB by nvidia-smi. Time
grows 2.3 times for 3.3 times the text; memory grows with the text, so about 150M words is
what this card holds.

For the record, the same three counters this morning: about 9 core-minutes for 30M words
on processor cores (fold.py). Now 0.30 minutes of one small pod.

## The pair (19:20 UTC): the counter adds nothing to a trained transformer

Written before it ran (`RACE.md`, "The pair"): score every exam sentence by the sum of the
two models' log-probabilities and compare with the transformer alone at the same total
minutes. Line: ahead by 1.0 or more at the transformer's two longest runs, or under 0.3.

Result: -0.10 beside the 4-minute transformer and -0.40 beside the 17-minute one (pair
64.39 and 65.84; the transformer alone at the same minutes 64.48 and 66.24). Ahead only
beside the 1-minute transformer, by 0.16 to 0.32, which is the spread between two runs of
the counter. I had expected a small gain at every budget. It is not there.

So the day's two questions have plain answers. At equal cost counting wins under a minute
of an A40 and loses from about two minutes on. And what it knows is a part of what the
transformer learns, not something beside it.

What is left standing: the fast counter (`fast.py`, `kinds_fast.py`), which makes three
counters on 30M words in 17 s and on 100M words in 41 s, checked to the last bit against
the slow one; a race harness that runs both sides on one pod by stages (`pod/race.py`,
`pod/pair.py`); and the lesson of 18:35 (check pieces per word before trusting a
transformer baseline on new text).

## The pair, paradigm by paradigm (19:28 UTC): a correction to the line above

"What it knows is a part of what the transformer learns" is too strong. The table by
paradigm (`runs/race_a40/per_paradigm.csv`) says the two differ a great deal: the counter
is ahead of the 17-minute transformer by 3 points or more on 19 of 67 paradigms (islands,
irregular nouns, what a verb takes; 82.9 against 44.2 on one island paradigm) and behind
by 3 or more on 34 (a licensor, an antecedent, a missing noun; 47.0 against 96.6 on the
worst). The better of the two per paradigm, chosen with the answers in hand, is 69.06
against 66.19.

The plain sum cannot use this: it keeps 7.0 of the counter's 10.1 where the counter leads
and gives up 4.9 of 13.1 where it trails, +2.29 against -2.64 over all paradigms. Using
it would need something that says, sentence by sentence, which of the two to believe. At
most that is worth 2.9 points here, and the transformer gains 1.9 by itself from 4 to 17
minutes. Not built.

Lesson: an overall score that does not move says nothing about whether two models know
the same things. Look paradigm by paradigm before writing the reading.

The pod's part is over: the Remote Control session is ended and João has been told he can
stop the pod. Everything used in these notes is in `runs/race_a40/`.


## A hole in the counter, read off the family table (written 19:39 UTC, before any number)

The table by family and the split of the night (`runs/parts_dev.json`) say one thing I had
not acted on. The counter guesses the kind from the kinds before, and then the word inside
the kind from the **exact words** before and from nothing else. So when the two sentences
of a pair have the same kinds ("herself" against "themselves", both one kind), the kinds
before never get a say in which word it is. Four families are like that in every pair
(anaphor number 42.8, anaphor gender 37.6, principle A c-command 47.2, principle A domain
2 56.2 on 9.8M words), and the word part is against the kind part in a dozen more.

Test, on this machine, 9.8M words, one counter of 399 kinds (58.51 on the open half), so
it costs minutes and no pod: add a second guess of the word inside its kind, counted from
the **kinds** of the three words before (word given its kind and those kinds, falling back
to two, one, none), and mix it with the exact-word guess. The share of each is picked on
held-out text, never on the exam. `tests/inside.py`.

Line: **+2.0 on the open half (60.5 or more) with held-out bits per word no worse.** Then
it goes into the fast counter and the race's counting points are redone when there is a
pod again. Under that, the hole is real but small and it changes nothing.

What I expect: +1.0 to +1.5, short of the line. Anaphor number above 75 (from 43), anaphor
gender near 50, the other two unchanged, a few tenths elsewhere.

Not a clean look: the open half has been looked at many times since the 12 of the night.
The hidden half stays untouched.

**Result (19:41 UTC, `tests/inside.py`, `runs/inside_9800k_399.json`): line not met, +0.16.**

| the word inside its kind is guessed from | open half | held-out bits per word |
|---|---|---|
| the exact words before (as it is) | 58.51 | 7.452 |
| exact words and the kinds before, mixed (share 0.3, picked on held-out text) | 58.67 | 7.397 |
| the kinds before only | 58.70 | 7.529 at best |
| nothing: the kind part alone (not a model, a look) | 55.62 | |
| the exact words at half weight (not a model, a look) | 59.59 | |

- It predicts held-out text better by 0.056 bits per word and the exam does not move.
  Prediction and grammar come apart once more.
- **What I expected was wrong.** Anaphor number stays at 42.6 (I wrote "above 75"). In
  "renee hasn't hurt herself" the subject is three words back and the kinds of "hasn't
  hurt" say nothing about her. Counted over all text the three kinds before are too thin
  to outweigh that "themselves" is the more common word. The subject has to be found, not
  just be near: the far word again, at a distance of three.
- The kind part alone wins big where the exact words mislead (superlative quantifiers 1
  from 61 to 82, intransitive 57 to 71, ellipsis 2 from 41 to 63, animate subject 75 to
  87) and loses as much where the exact words carry the answer (principle A domain 1,
  tough against raising 2) or where the kinds are the same (four families at zero). Over
  the 63 families where the kinds differ it is a wash: 58.4 against 58.5.

So the hole is real and small. It changes nothing in the race, and it is one more counted
step that helps prediction without helping grammar. Not built into the fast counter.

## Needs: every word may need another word somewhere in its sentence (written 19:50 UTC, before any number)

Not another vote. Everything counted so far adds evidence up, and a sum cannot say
"never" (the lesson of the veto and of the product). The far-word families are about
"never": "themselves" never comes without something plural before it, "ever" never
without a licensor, a verb that takes an object never ends its clause without one unless a
"what" came before. The shape is **one of several words must be there**, an OR, and no
pair table holds an OR.

The probe (`tests/needs.py`), 9.8M words, one counter of 399 kinds, this machine:
- For a word and the rest of its kind, look at each place it occurs and note which kinds
  and which of the 1,000 most common words stand before it in the sentence, and which
  after.
- Build greedily the smallest set of those such that the word almost always has one of
  them and the rest of its kind much less often. A member is added only while it pays for
  itself (25 bits). The same the other way round gives what the word avoids.
- A sentence then loses, for each word whose need is not met (or whose avoided company is
  there), the logarithm of how rare that is in the text. Nothing is added when a need is
  met: the counter already rewards what is there.
- This is a penalty on whole sentences, so it is not a next-word predictor and has no bits
  per word. It is judged on the exam only. All words get their needs by the same rule,
  none is picked by hand.

Known relatives, from memory: trigger pairs (Rosenfeld 1996), rules that hold without
exception and their "conviction" (Brin and others 1997), covering algorithms for rule sets
(CN2, RIPPER), corpus work that finds polarity words by their licensors (Lichte and Soehn
2007). I know of none used as a veto on a language model and judged on this exam, and I
have not searched.

Line for the probe: **+2.0 on the open half (60.5 or more) and anaphor number at 75 or
more** (it is 42.8). Then it is the idea I bring to João, with a full test. Under +1.0 it
is dropped. In between I say so and it is his call.

What I expect, having been too hopeful four times today: +0.8, anaphor number at 65.

**Result (19:48 UTC, `runs/needs_1000_25.json`): +0.57, under the +1.0 I set for dropping it. Dropped in this form.**

| | open half |
|---|---|
| as it is | 58.51 |
| with the needs (the judged one) | 59.08 |
| with needs and avoided company | 59.36 |

- Anaphor number 53.4 (line 75, my guess 65). 909 of the exam's 2,510 words got a rule in
  30 seconds.
- **It moves the right families and it is not a veto.** Up: questions with an object gap
  62 to 76, principle A c-command 47 to 61 (to 67 with avoided company), anaphor number 43
  to 53, the two "what against that" families without a gap +5 each. Down: wh island 62
  to 53, anaphor gender 38 to 29, "there" with quantifiers 39 to 31, "what against that"
  with a gap 10 to 5.
- **Why it is weak: the needs found are not without exception.** The middle rule costs
  0.4 bits when it is not met, and only 8 of 898 cost more than 3. "herself" has one of
  its set 59% of the time, "themselves" 55%, "ever" 58%. Two reasons, both seen in the
  rules. The text is not as strict as I assumed ("all by himself", "do it yourself", "ever
  since"). And the set that would make a need strict is not a set of my kinds: the kinds
  come from the words right next to a word, and they do not hold "female", "plural thing
  that can act" or "licensor". "himself" gets the kind of names in its set and "herself"
  does not, because the text has more men, so "katherine ... himself" passes.
- What it does find by itself is real grammar: "than" needs a comparative before it (3.4
  bits), "woke" needs "up" after, "fewer" needs a plural after.

So the eleventh counted step is again a half step, for the same reason as the tenth: the
rule is simple once the right feature of the far word is in hand, and that feature
(gender, number of the thing that acts, being a licensor) is what my kinds do not give.
A trained network gets those features from every sentence a word is in. If there is a
next idea in this line, it is about where such features come from without training, not
about one more way of using kinds.

## Company: a word's features from every sentence it is in (written 19:51 UTC, before any number)

The two probes above stop at one wall: the kinds come from the words right next to a word
and do not hold what a far word answers to. This is the one direct test of that reading,
and the last probe before João chooses.

A second set of kinds, by **company**: for each word seen 20 times or more, count which of
the 1,000 most common words stand anywhere in its sentences (not next to it), turn the
counts into how surprising each is, cut that down to 50 numbers per word by one
decomposition, and sort the words into 200 groups. No training, a few seconds. A woman's
name should land with other words that share sentences with "she" and "her", whatever
stands right next to it. `tests/sentence_company.py`; the needs probe then may use "a word of
company group g is before / after" as a member of a set.

Line: **needs with company groups reach 60.5 on the open half (they are at 59.08
without), and anaphor gender reaches 60** (it is 37.6 as it is, 28.8 with needs). Under
59.6 the reading "the wall is the features" has no support from this probe and I stop
probing. In between I say so.

What I expect: 59.6, anaphor gender 50.

Known relatives, from memory: this is latent semantic analysis (Deerwester 1990) and the
wide-window end of word vectors (Schütze 1993; Levy and Goldberg 2014 on such counts and
word2vec). Nothing new in the groups. The question is only whether they make needs strict.

**Result (19:52 UTC, `runs/needs_1000_25_company200.json`): nothing. 59.06 with company
groups against 59.08 without; anaphor gender 28.8 both times. Under the 59.6 I set, so I
stop probing here.**

- The groups came out by subject, not by what grammar asks. "mark" sits with "david
  michael jack bob" as hoped, but "katherine" sits with "mother father son born married
  wife daughter queen" and "susan" with "london hall theatre palace". "herself" took no
  company group into its set; "themselves" took one and gained 3 points of cover.
- So the quick way to features from whole sentences (counts, one decomposition, 200
  groups) does not give gender or number. My reading "the wall is the features" may still
  be right, but this probe gives it no support, and I have no cheaper way to them.
- Three probes after the race: +0.16, +0.57, +0.0 on top of the second. Nothing here
  changes the race or my recommendation.

## Correction after João's question (20:04 UTC): more text is not measured, and my "best case" was a cautious case

João, 19:59: "Didn't it still was much better at the same time? ... what is the actually
big problem? Is it not scaling even with more words? ... what if we, in parallel, in
different dimensions, run several counters together?"

He is right on the first two. Counting was ahead at both sizes at the same compute, and I
have no point after 0.69 minutes because the card was full, not because the curve stopped.
What I told him at 19:33 as the best case with more text ("level to four minutes") let the
minutes grow in step with the text; measured they grow more slowly (2.34 times for 3.33
times the text). Carried on as measured, counting stays ahead of this transformer through
17 minutes; with a shrinking gain it is passed at 4 or 5. The table is in `RACE.md`,
"Correction, 20:04 UTC". I withdrew the card of 19:33, told him, and put the next test of
text in front of him (an 80 GB card, the code as it is, 250M words, about an hour).

His third point, several counters that look in different ways, together: the race counter
is three of one way. One at a time the other ways gave 0 to +1. Together they have never
been run. That test starts now on this machine.

## João's idea: several counters that each look in a different way, together (written 20:07 UTC, before any number)

The race counter is three counters that differ only in how many kinds they have. All
three sort words by the same company: the words right next to a word. On 9.8M words they
score 60.08 together, and three more of the same (100, 600, 800 kinds) leave it at 59.91
(`tests/many.py`, from the saved runs). More of the same way is flat.

João's question (19:59): what if several counters run in parallel "in different
dimensions"? The fair reading that costs no new machinery: the same counter, but the
words are sorted into kinds by a **different company** each time.
- skip one: the words two away on each side;
- sentence: the other words of the same sentence, wherever they stand;
- skip two: the words three away.
Each then counts as before (the next kind from the four kinds before, the word inside its
kind from the exact words before) and all are mixed word by word, as the three are now.
Why it could work where more of the same does not: "herself" and "themselves" are one
kind by their neighbours, so those counters decide between them on exact words alone. By
the word two away ("she ... herself", "they ... themselves") they may be two kinds, and
then that counter's four kinds of context get a say.

How the kinds are made: the sorting code is unchanged; it is fed the text re-ordered so
that the pairs it sees are the pairs of that way (every second word; every third word;
each sentence shuffled). `tests/lenses.py`.

Order fixed now: 400, 200, 300 by neighbours (the race counter), then skip one with 400
kinds, sentence with 400, skip two with 400, skip one with 200. Seven in all.

Line: **all seven reach 62.1 on the open half (+2.0 over the three).** Under 61.1 (+1.0)
the idea does not pay in this form. In between I say so. I also give the product (the
average of the logarithms) beside the mixture, as `many.py` does, but the mixture is the
judged one.

What I expect: 60.9, anaphor number at 55.

**Result (20:15 UTC): line not met. The seven score 58.72, under the three alone (60.08).**
My expectation (60.9, anaphor number 55) was wrong on both counts.

| counters, added in the fixed order | open half | bits per word |
|---|---|---|
| 400 + 200 + 300 by neighbours | 60.08 | 7.336 |
| + skip one, 400 | 59.67 | 7.293 |
| + sentence, 400 | 58.92 | 7.284 |
| + skip two, 400 | 58.58 | 7.275 |
| + skip one, 200 (all seven) | **58.72** | 7.267 |

Alone: skip one 57.43 (400) and 57.57 (200), skip two 54.99, sentence 54.59, against
58.51 to 59.48 for the three by neighbours. Product instead of mixture: 57.97. Weights
fitted on half the held-out text instead of equal weights (a check made after the look,
it does not move the line): 58.98 for the seven, 60.01 for the three.

What happened:
- The new ways do sort the far-word pairs apart: herself/themselves, herself/himself,
  ever/often and only/even are two kinds each under every new way.
- Prediction got better with every counter added (7.336 to 7.267 bits per word) while
  the exam fell. This is the lesson of the Fold night again: likelihood and minimal
  pairs come apart across kinds of evidence.
- Families that need a far word went up 3 to 5 points (anaphor number 45.2 to 49.0,
  c-command 44.6 to 48.0, principle A case 2 39.8 to 44.2, adjunct island 63.8 to 68.6).
  Families decided by the word next door went down 4 to 22 (determiner and noun 92.2 to
  85.6, regular plural subject and verb 70.8 to 64.4, superlative quantifiers 60.2 to
  49.2, only as licensor 55.2 to 32.8). A counter that sorts words by far company is
  blunt about near company, and the mixture lets it vote on everything.
- Each new counter still looks only at the four places before the word. The way of
  sorting changed; how far the counter sees did not.

Reading: several counters "in different dimensions" bring a little of what is missing
and lose more of what was there, when they are mixed with equal say on every word. Same
shape as the pair with the transformer (`RACE.md`). What is not tested: a way to let
each counter speak only where it knows better. With the answers in hand, the best
counter per family would be the ceiling to look at before building that.
Cost of the test: about 7 minutes of processor time for the four new counters.

## Forgetting runs seen once: what does the memory fix cost? (written 20:24 UTC, before any number)

João, 20:08: the memory grows almost as fast as the text (27 GB of card for 100M words,
about 2,000 GB at 10 billion); "can't we just fix this a lot?". Measured at 20:09 on 9.8M
words: 95 of 100 five-word runs are seen once, and runs of 3 to 5 words seen twice or
more are 17% of all of them.

The fix to measure: the finished tables do not keep a run of words that was seen once.
Its share of the count goes to the shorter run, as if it had never been in the table.
Done exactly, with no new table code: the first Kneser-Ney discount of that length is set
to 1 (`rhyme/kn.py::_discounts`, switched by the spare column 5 of the counts of counts),
so a once-seen run adds nothing of its own and all of its weight falls to the shorter
context. "Seen once" for the longest run is its plain count; for shorter runs it is the
Kneser-Ney count (one distinct word before it), as the counter uses everywhere.

Variants, each on the three race counters (400, 200, 300 kinds, same kinds as before) on
9.8M words, mixed word by word:
- A: as it is (must give 60.08 again);
- B: forget once-seen runs of 5 exact words;
- C: of 4 and 5; D: of 3, 4 and 5;
- E: D, and the kinds' own table forgets once-seen runs with 3 and 4 kinds before.
For each: open half, bits per word on held-out text, and how many table entries are
still needed (an entry is needed if it is counted twice or more, or if a longer run that
is kept reads its context from it). `tests/forget.py`.

Line: **D keeps the mixed score within 0.5 of A and needs under a third of the word-table
entries.** Then forgetting is the first step of the plan for 1B words. If D costs more
than 1.5 points, forgetting is not free and the plan must rest on counting in pieces and
keeping tables off the card. In between I say what it costs per unit of memory.
What I expect: C costs 0.3, D costs 0.7 and keeps a fifth of the entries; E costs 1.0.
The comparison is exact (same kinds, same text, one switch), so there is no run-to-run
noise in it, only the exam's own.

## The target João set at 20:17, and the spotter (written 20:29 UTC, before any number)

João, 20:17: "keep fixing it until it works better than a transformer ... make it work".

**Target, fixed now.** On one pod, same exam, cost = minutes: a model built on the counter
is ahead of the transformer at each of the three marks of the race, 1, 4 and 17 minutes
(the transformer had 60.53 at 1.05, 64.28 at 4.27 and 66.19 at 17.03 minutes on the A40).
Counting already holds the first mark (62.3 at 0.69). Each side may read the text it can.
Whatever is added to the counter has its minutes counted. One look at the hidden half at
the end, for both. In the cloud, on 9.8M words, the same target reads: reach the
transformer's end score there (63.8 after 811 core-minutes) in under 100 core-minutes.

**What is in the way** (the family table of the race, 100M words against the transformer
at 17 minutes): the counter trails by 3 points or more on 34 families. Six of the seven
largest gaps are choices between two words of the **same kind** that a far word decides:
only/even with "ever" later (47 against 97), herself/themselves (48 against 94),
herself/himself (41 against 69), ever against another adverb (39 against 59, two
families), reflexives under c-command (52 against 73). The counter picks the word inside
its kind from the four exact words before, and when it has not seen those it drops the
far ones first. Counting the far words as well has been tried five ways (far kinds,
inside, needs, company, lenses) and each gave under a point: a count cannot say "never",
and every table that adds evidence also adds its own noise with an equal say.

**The spotter.** Keep the counter exactly as it is. Add one layer that reads the whole
sentence so far and re-weighs the counter's choice of the word inside its kind:

    P(word | kind, sentence so far) = counter's share x exp(sum of weights), rescaled

for the 64 most frequent words of each kind (the rest keep the counter's share). One row
of weights per thing seen: each kind and each exact word at each of the 8 places before,
each kind and each word anywhere earlier in the sentence, and a bias. With all weights
zero it is the counter. The weights are learned in one pass over the same text: at each
word, raise the real word and lower the others by the share the model gave them. This is
gradient descent on one layer, with no attention and no hidden layer. It is not
weightless any more, and I say so wherever it is reported. Its processor time is counted.
Because it learns against the counter's own shares, it can only learn what the counter
does not already say, and a negative weight is a veto, which no count could give.
Known relatives: maximum entropy language models with triggers (Rosenfeld 1996),
discriminative n-gram models (Roark 2007), residual and energy-based language models.

Line for the first build (one counter of 399 kinds on 9.8M words, 58.51 on the open half,
spotter on the word inside its kind only): **60.5 (+2.0) is a full step**, the first since
kinds only; under 59.5 (+1.0) it is another half step and I stop this form. Also reported:
bits per word on held-out text (must not get worse), processor time, and the six families
above. What I expect: 60.3; herself/themselves above 80, only/even above 70.
Step sizes are picked on the text (bits per word on a held-out slice), not on the exam.

**Result of the forgetting test (20:30 UTC): line met. Forgetting once-seen runs is close to
free, and the tables shrink by 2.3 to 6.3 times.** Three counters mixed, 9.8M words:

| variant | open half | bits per word | table entries kept |
|---|---|---|---|
| A: as it is | 60.08 | 7.336 | 131.3M (100%) |
| B: forget once-seen runs of 5 words | 60.09 | 7.333 | 98.0M (75%) |
| C: of 4 and 5 | 60.04 | 7.324 | 71.5M (54%) |
| D: of 3, 4 and 5 | 59.99 (-0.10) | 7.313 | 57.0M (43%); word table alone 16%, sums by kind 11% |
| E: D, and the kinds' tables forget too | 59.71 (-0.38) | 7.313 | 20.8M (16%) |

- My expectation (D costs 0.7, E costs 1.0) was too gloomy. Prediction gets better, not
  worse, when once-seen runs are dropped (7.336 to 7.313 bits per word).
- One family pays for D: only as licensor falls by 25 points (it was decided by long exact
  runs seen once); superlative quantifiers gain 6. The rest move by under 3.
- The count of kept entries is exact for the word table and the sums by kind (an entry is
  kept if counted twice or more or if a kept longer run reads its context from it); for
  the kinds' tables it is an estimate from the counts of counts.
- What this does not fix: the tables are still built by counting every run first. On the
  card the peak is the building, not the finished tables. The build has to go in pieces
  (count a slice, keep what is seen twice in the slice or carry the once-seen forward,
  merge), which is the engineering for the pod. And the law is unchanged: runs seen twice
  or more grow as fast as the text (exponent 1.08 measured at 20:09), so this buys a
  factor of 6, once.

**First build of the spotter (20:39 UTC): 58.51 to 59.51 on the open half (+1.01), between
the lines.** One counter of 399 kinds on 9.8M words; the spotter re-weighs the 8,562 words
that are among the 64 most frequent of their kind (92.5% of the text); one pass, 53 s of
processor time on top of the counter's 20 s (kinds already sorted).

| | counter | with the spotter |
|---|---|---|
| open half | 58.51 | 59.51 |
| held-out text, bits per word | 7.4523 | 7.4226 |
| only as licensor | 32.2 | 58.8 |
| herself / themselves | 42.8 | 66.4 |
| reflexive under c-command | 47.2 | 64.8 |
| ever, family 1 / family 2 | 36.2 / 33.8 | 43.8 / 35.6 |
| herself / himself | 37.6 | 38.6 |

- The families it was built for moved by 18 to 27 points, the first time anything has
  moved them. Gender did not: a name is one exact word with few sightings near a reflexive.
- Lost most: only scope -5.0, existential there quantifiers 2 -4.2, irregular past
  participle adjectives -3.4, superlative quantifiers 1 -3.4.
- My expectation (60.3; herself/themselves above 80, only/even above 70) was too high.
- A mistake on the way, caught by its own number: the first run learned against the
  counter's shares on the text the counter had counted, where the counter already "knows"
  every word (0.14 bits for the word inside its kind). Held-out text got worse. Fixed by
  leaving the sighting being guessed out of the counts, exactly (the reverse of the count
  update, without touching the tables): 2.01 bits, like held-out text.
- Step size picked on held-out text: 0.01 to 0.2 tried, 0.1 best (7.4226). Two passes at
  0.03 give what one pass at 0.05 gives.
- Looks at the open half for this build: three (two on an eighth of the text while
  finding the mistake above, one on the full pass).

## The spotter, second build: it also corrects the choice of kind (written 20:41 UTC, before any number)

The first build only re-weighs the word inside its kind. Most families differ in the
kind itself (a plural noun for a singular one, a verb form for another). Same idea one
level up:

    P(kind | sentence so far) = the chain's guess x exp(sum of weights), rescaled over all kinds

One row of 399 weights per thing seen (the same things: kinds and words by place up to 8
back, kinds and words anywhere earlier, a bias; exact words only for the 30,000 most
frequent). Learned in the same pass, against the chain's guess with the sighting being
guessed left out of the chain's counts.

Line, one counter of 399 kinds on 9.8M words, both parts together: **61.0 or more (+1.5
over the first build's 59.51) is a full step for the kind part; under 60.25 (+0.75) it is
a half step.** What I expect: 60.7, determiner and noun across an adjective above 80.
Relatives: this part is what `far.py` (far kinds vote, +0.7) and `rest.py` (a small
network on the rest, +1.4 to +1.7) tried; new here are the exact far words, the veto,
and learning against the left-out chain.

**Second build (20:51 UTC): 60.16 on the open half with both parts (+1.66 over the
counter). The kind part by my line is a half step (+0.65 over the first build; alone
59.27).** Held-out text 7.4523 to 7.2230 bits per word, the largest gain in prediction any
addition has given. Processor time 582 s for the pass (the kind part is 9/10 of it: the
chain's guess for all 399 kinds at every word), on top of 18 s of counting.
Step size of the kind part set on held-out text with a quarter of the text: 0.03, 0.1,
0.3, 1, 3 gave 7.399, 7.354, 7.318, 7.370, 7.818; 0.3 taken.
The kind part moved: superlative quantifiers 1 +12.8, existential there quantifiers 2
+9.6, negation scope +8.6, object-gap questions +5.2, tough 1 +5.2, wh/that no gap +3.4
and +4.6. It hurt: echo question island -8.6, superlative quantifiers 2 -4.6, tough 2
-4.2, object extraction -3.8. It did not move agreement: determiner and noun across an
adjective 54.2 to 58.6 and 59.8 to 58.8 (expected above 80), distractor agreement 39.4 to
38.6, subject and verb within a point.

Why agreement did not move, from single pairs (`rebecca was criticizing those good
documentaries / documentary`): the kinds are clean (this 17, these 103, those 129; dog
355, dogs 211), but the nouns of the exam are rare words spread over many noun kinds
(documentaries 225, documentary 299, legislature 398, cashier 237). The chain has seen
"those, a kind-73 adjective, a kind-225 noun" a handful of times at most, falls back to
the adjective alone, and gives the two nouns nearly the same (-9.4 against -10.0 bits).
The word inside its kind then decides by frequency (kind part alone 57.0, both 54.2).
The spotter's rows vote one thing at a time: "those two places back" raises plural kinds
a little everywhere, also in "those in power". What never happens is the pair: "those"
two back and an adjective one back, then a singular noun.

## The spotter, third build: pairs (written 20:54 UTC, before any number)

Add rows for two things seen together, for the kind part: the kinds at places 1 and 2;
the coarse kind (one of 64) at place 1 with the kind at 2 and with the exact word at 2;
the kinds at places 1, 2, 3, fine and coarse; and the kind at place 1 with each kind
anywhere earlier. For the word inside its kind: the kinds at 1 and 2, and the kind at 1
with each kind anywhere earlier. A row for a pair learns from every noun kind at once,
which the chain's table cannot, and its negative weights are the veto.

Line, one counter of 399 kinds, both parts: **61.2 or more (+1.0 over the second build's
60.16) is a full step for pairs; under 60.66 (+0.5) a half step.** Expected: 61.0, and
determiner and noun across an adjective (family 1) above 70 from 57.6.
Which sets of rows to keep is decided on held-out text with a quarter of the text.

**Pairs: not kept, no exam look (21:05 UTC).** On held-out text with a quarter of the text
the kind part gives 7.3176 with single rows, 7.3243 with pairs, 7.3364 with the three
places, 7.3493 with all (step 0.3; smaller steps are worse for each). A direct look at four
agreement families after half a pass (`scratchpad/agree.py`, a look at the open half for
those four families only): with or without pairs the kind part moves determiner and noun
across an adjective from 57.0 to 59.4 or 60.6 right, and the kind bits between the good and
the bad sentence stay at a median of 0.7 where several bits are needed. So pairs were not
the reason.

**The likelier reason: how the spotter learns, not what it sees.** Each row had one step
size, shrinking with every use of the row. A row such as "those, two places back" is used
15,000 times, so by the time it meets a rare noun kind its step is a hundredth of the
first one: about +0.5 nats for a kind seen 100 times after it. Rare kinds are exactly the
exam's nouns.

## The spotter, third build: every weight keeps its own step size (written 21:20 UTC, before any exam number)

The step of a weight now shrinks with that weight's own history (AdaGrad per weight, with
a floor of 1 under the history so that a small push stays a small step). Picked on
held-out text with a quarter of the text, both parts: floor 1 and step 0.05 give 7.3002
(0.1: 7.3268, 0.3: 7.6709, 1.0: 9.85; floor 0 at 0.01 to 0.1: 7.48 to 8.76; floor 0.1 at
0.03 and 0.05: 7.3181 and 7.3318). The earlier rule gave about 7.31 at the same point.
Rows as in the second build (no pairs).

Line, unchanged from the pairs section, one counter of 399 kinds, both parts: **61.2 or
more (+1.0 over the second build's 60.16) is a full step; under 60.66 a half step.**
Expected: 60.9; determiner and noun across an adjective (family 1) above 65.

**Third build (21:24 UTC): 60.80 on the open half with both parts (+2.29 over the counter,
+0.64 over the second build), between the lines.** Kind part alone 59.87 (was 59.27), word
part alone 59.38 (was 59.51). Held-out text 7.2028 bits per word (counter 7.4523).
Processor time 922 s for the pass, 18 s of counting, about 100 s of sorting into kinds.
Moved most against the counter: only as licensor +21.8, herself/themselves +20.6,
superlative quantifiers 1 +17.6, c-command +14.2, negation scope +12.0, existential there
quantifiers 2 +9.6, ellipsis 2 +8.2, object-gap questions +6.6, tough 1 +6.0, determiner
and noun across an adjective 1 +5.4 (59.6, expected above 65). Lost most: echo question
island -7.0, object extraction -4.6, tough 2 -4.6, only scope -4.4.
One counter so far: 58.51, 59.51, 60.16, 60.80. On the same machine the transformer had
58.1 after 120 core-minutes and 61.7 after 360; this is about 18.

**The three race counters, each with its spotter, mixed (21:31 UTC): 62.41 on the open half
(60.08 without, +2.33); 7.0802 bits per word on held-out text (7.3361 without).**

| counters | open half | bits per word | processor time, counting and spotter |
|---|---|---|---|
| 399 kinds | 60.80 (58.51 without) | 7.2028 | 940 s |
| + 199 kinds (alone 61.36, 59.48 without) | 62.01 | 7.1079 | 1,454 s |
| + 299 kinds (alone 61.75, 59.37 without) | **62.41** | 7.0802 | 2,130 s |

Add about 210 s for sorting the words into kinds three times: about 39 core-minutes in
all. The transformer on this machine and this text: 58.1 after 120 core-minutes, 61.7
after 360, 63.8 after 811. So the spotted counters pass the transformer's 360-minute
score in 39, and the transformer passes 62.41 near 510 core-minutes (a straight line
between its last two points): about 13 times the compute. Before the spotter the ratio
was 3 to 5 (and 35 on this machine for the plain three counters at 30M words).
**The cloud target (63.8 in under 100 core-minutes) is not met: 1.4 points short.**
Looks at the open half for the spotter so far: 3 for the first build, 1 each for the
second and third, 2 for the other counters, 1 four-family look for pairs.

## The spotter on the pod, step 1: 100M words (written 21:38 UTC, before any number)

João chose the A40 again (card, 21:33). `pod/spot_pod.py` makes the three race counters on
the card with `fast.py` as in the race, hands each one's tables to the host, and learns
its spotter on the pod's cores from every 4th word (25M of the 100M; the whole text would
take about 2.6 core-hours per counter with this code). Checked here on 3M words: runs end
to end. The spotter's pass is not yet on the card, so this step measures what the spotter
is worth with ten times the text, not yet what it costs on the race clock.

Line: **the three counters with their spotters reach 64.3 on the open half** (the
transformer's score at the 4-minute mark; the counters alone had 62.1 and 62.5 there).
Then the 4-minute mark is a matter of moving the pass onto the card. **Under 63.3** (less
than +1.0) the spotter is worth less with more text than here (+2.33 on 9.8M words) and
the plan changes. In between I say so. Expected: 64.5.
Settings are the ones picked here on held-out text (step 0.05, floor 1, one pass).

## A second pass of the spotter (written 21:41 UTC, before any number)

While the pod waits for João's approval: the same spotter on one counter of 399 kinds,
two passes over the 9.8M words instead of one (same step, the step sizes carry on from
the first pass). Twice the processor time. Line: **+0.5 or more over 60.80 on the open
half is worth the second pass; under +0.25 it is not.** Held-out bits per word reported
(7.2028 after one pass). Expected: +0.3.

**Two passes (21:47 UTC): 61.30 on the open half, +0.50 over one pass, at the line.** Kind
part alone 60.17 (59.87 after one pass), word part alone 59.59 (59.38). Held-out text
7.1901 bits per word (7.2028). Processor time 1,755 s against 875.
Not a clean comparison: between the two runs the list of words the spotter may re-weigh
grew from 8,562 to 12,508 (a `break` that cut the list at the first rare word became a
`continue`, for the pod), which touches the word part. The kind part does not depend on
that list, so its +0.30 is the second pass alone; the rest is one or the other.
Reading: a second pass is worth about +0.3 to +0.5 for twice the time. On the pod the
same time buys a second counter or more words, so one pass stays the setting there.

## The spotter's learning, faster (22:02 UTC)

Where the time of the kind part went, per word on one core: the chain's guess for all 399
kinds 38.9 millionths of a second (2,000 look-ups in its table), the weights 45, the rest 0.2.
Two changes in `spot.py`:
- The chain's counts are laid out once per counter so that the guess for all kinds needs no
  look-ups: plain arrays after 0, 1 and 2 kinds, a short list of the kinds that did follow
  after 3 and 4 (`Lists`, `kinds_all_fast`). Same numbers as before: largest gap 2.2e-16
  over 20,300 places, with and without the sighting left out. Laying out: 17 s at 9.8M words.
- A weight is only stepped where the push on its kind is larger than `small`.

A quarter of the text, kind part only, 4 cores, processor seconds for the pass (laying out
included) and held-out bits per word (counter alone 7.4523):

| | seconds | held-out bits |
|---|---|---|
| as before | 172 | 7.3079 |
| laid out, every weight stepped | 127 | 7.3092 |
| small 0.0001 | 90 | 7.3113 |
| small 0.001 | 69 | 7.3135 |
| small 0.01 | 51 | 7.3840 |

The two first differ only by the order in which four threads write. With small 0.001 the pass
costs 21 millionths of a second per word instead of 70, for 0.004 of the 0.143 bits gained.
On the pod (7.65 cores) that is still about 4 minutes for three counters at every 4th word of
100M, so for the 4-minute mark the kind part has to go on the card; the word part (5 millionths
per word) can stay on the cores and run at the same time.

## Why agreement across an adjective does not move, and weights shared by groups of kinds (written 22:07 UTC, before any number)

The four families "this/these ADJECTIVE noun" stand at 58 to 64 on one counter (the
transformer: 72 to 84), while without the adjective they are at 86 to 92. Checked today: the
kinds are clean about number (the kind of a plural exam noun is 94 to 99% words in -s, of a
singular one 1 to 6%), and the nouns are not that rare (median 145 sightings). So the kinds
are not the problem. The chain is: "this, adjective kind, noun kind" is a thin cell (about 30
adjective kinds times 60 noun kinds), so it falls back to "adjective kind, noun kind", which
knows nothing about number. The spotter has the row that should fix it ("this" two back, and
the pair rows tried at 20:55 had "this two back with the group of the word one back"), but
each row holds one weight per kind, and the push on one plural-noun kind is its probability,
about 0.005: with the step floor a row needs thousands of sightings to move it. There are
some 60 plural-noun kinds and each has to be pushed down alone.

Change: next to its weight per kind, every row gets a weight per group of kinds (the 64 and
the 16 groups the counter already has, grouped by what follows them), added to the score of
every kind of the group. The push on a group is the sum over its kinds, so "after this, no
plural noun" is learned from tens of sightings, for all plural kinds at once. Cost: 80
weights more per row next to 399.

Lines, one counter of 399 kinds:
1. A quarter of the text, kind part only, held-out bits: 7.3092 now. **Kept for the full
   run if 7.299 or lower** (0.01 bits).
2. Full pass, both parts, open half: 60.80 now. **61.3 or more is a gain; under 61.0 it is
   not kept.** The four adjective families (61.0, 58.4, 63.8, 59.6; mean 60.7) should gain 5
   points on average if the diagnosis is right.
3. If 1 holds, the pair rows get a second try on held-out bits (they failed at 20:55 with
   weights per kind only).
Expected: 7.29, 61.4, adjective families +6.

**Result (22:20 UTC): not kept.** A quarter of the text, kind part only, held-out bits per word:

| rows | weights | held-out bits |
|---|---|---|
| single (as raced) | per kind | 7.3092 |
| single | + 64 groups | 7.3092 |
| single | + 64 and 16 groups | 7.3277 |
| + pairs | per kind | 7.3106 |
| + pairs | + 64 groups | 7.3207 |

Line 1 asked for 7.299. None is under 7.3092, so no full run and no exam look.
What the kind part says after "this/these + adjective" (exam contexts, kinds of the exam's
nouns; one full pass), next to what the 9.8M words themselves show at such places:

| | singular to plural after "this ADJ" | plural to singular after "these ADJ" |
|---|---|---|
| the text (4,070 and 557 places) | 24.6 to 1 | 21 to 1 |
| chain | 4.3 to 1 | 5.4 to 1 |
| spotter, single rows | 5.1 to 1 | 8.2 to 1 |
| spotter, pairs and groups | 5.6 to 1 | 7.7 to 1 |

So the first half of the diagnosis holds (the chain leaks: in the thin cell "this, adjective
kind" a quarter of the mass falls back to "adjective kind", which is a fifth plural), and the
fix does not: the spotter moves it by a tenth of what is missing. Reason, as far as I can
see: about 25 rows speak at every word and share each correction, so the step has to be
small, and a correction that only one row (the pair) can make gets a twenty-fifth of a step
per sighting, with 557 sightings of "these ADJ" in the whole text. A hidden layer learns
"plural determiner two back, adjective one back" once for all determiners; this layer cannot.
Left as it is: 4 of 67 families, about one point on the mean if they reached the transformer.

## The spotter's kind part on the card (22:23 UTC)

`spot_card.py`: the same model and the same rows as `spot.py`, for thousands of words at
once in torch (the card on the pod, the processor here). The chain's guess for all kinds
comes from counts laid out on the device from `fast.Kinds`; the weights are stepped once per
batch (each weight gets the sum of the batch's pushes, its step history the sum of their
squares). Checked here by `tests/card_same.py` on 9.8M words, 399 kinds: the chain's guess at
4,000 words with and without the sighting left out, largest gap 0.00 (float64); the rows of
4,000 words, none differ (25.1 rows per word). Counting the kinds 3.8 s, laying out 8.4 s, on
4 cores. A quarter pass (2.45M words) on 4 cores: 58 s by the clock. As it learned: 5.1638
bits per kind in batches of 8,192 and 5.1567 in batches of 2,048, against 5.1548 word by word.

## A hidden layer (written 22:31 UTC, before any number)

The last section ended on what one layer of rows cannot learn. So: next to the rows' weights,
each row also gets a short vector (128 numbers); the vectors of the rows present are summed,
cut at zero, and a second table turns that into a push on every kind:

    P(kind | sentence so far) = chain's guess x exp(rows' weights + U relu(sum of rows' vectors)), rescaled

This is a small feed-forward net on top of the counter: no attention, a fixed window of 8
places plus "anywhere earlier in the sentence", learned by gradient steps in batches
(`tests/deep.py`; Adam for the new parts, the rows' weights as before). It is not weightless
and not new as an idea (count-based and neural models have been combined before); what would be
worth having is the cost, if the counter's 40 seconds leave so little for the net to learn
that minutes are enough. Kind part only, one counter of 399 kinds, 9.8M words.

Lines:
1. A quarter of the text, one pass, held-out bits per word: the rows alone give 7.309.
   **7.295 or lower to go on.** If not, up to 4 passes over the quarter; **7.28 by then or
   it is dropped.**
2. Then the whole text and the open half with the kind part only: the rows alone give 59.87.
   **60.6 or more is a gain**, and the four "adjective" families should gain 5 points on
   average. Seconds by the clock reported.
Expected: 7.29 after one pass, 7.27 after four; 60.5 on the open half. I am less sure of this
one than of most.

**Pod, step 1, result (run 21:51 to 22:36 UTC on the A40; written 22:39): 64.47 on the open
half with the spotters, 62.57 without. The line of 64.3 is met, by 0.17 (expected 64.5).
The time is not: 45 minutes by the clock.** One run, command as written, nothing changed.

| counters | without | with the spotter | held-out bits, without / with |
|---|---|---|---|
| 399 kinds | 62.50 | 64.03 | 8.3048 / 7.9864 |
| 199 kinds | 61.63 | 63.79 | 8.3621 / 8.0372 |
| 299 kinds | 62.51 | 63.93 | 8.3295 / 8.0112 |
| 399 + 199 | 62.14 | 64.24 | 8.1836 / 7.8593 |
| all three | 62.57 | 64.47 | 8.1457 / 7.8199 |

The spotter is worth +1.90 at 100M words (from every 4th word), against +2.33 at 9.8M (from
every word). 46 families up, 19 down. Up most: anaphor number 48.4 to 80.8, "only" as
licensor 54.0 to 82.6. Down most: adjunct island 67.4 to 60.0, "only" scope 54.4 to 47.2.

Seconds by the clock: counting on the card 44.9, tables to the host 29.0, the spotters'
passes 1,033 + 580 + 705 = 2,318 (277 core-minutes on 7.65 cores), scoring 309. The pass
cost 297 millionths of a second per word and core against 94 here: the tables of 100M words
no longer fit any cache, and the kind part asks them 2,000 times per word. Host peak 25.7 GiB
of 46.6, card peak 36.9 GB of 46.1. Numbers as reported from the pod: `runs/spot_pod_a40.json`.

Against the race: the transformer has 64.28 at 4.27 minutes and 66.19 at 17.03. This is 64.47
at 39.9 minutes of counting and learning. So the score of the 4-minute mark is there and its
minutes are not; the passes have to be about 13 times faster. That is what `spot_card.py`
(above) is for: on the card the kind part needs no look-ups at all.

## Pod, step 2: the spotter on the race clock (written 22:50 UTC, before the run)

`pod/spot_race.py`: per counter, counting on the card as before, then the spotter's kind part
on the card (`spot_card.learn`, batches of 8,192) while its word part learns on the pod's
cores from the tables handed to the host. Clock as in RACE.md: from the text going on the
card to the end of the last pass, scoring off the clock, a first go on 2M words untimed (it
compiles). Run here on 3M words on the processor: runs end to end.

Two runs, 100M words, counters of 400, 200 and 300 kinds, every 4th word:
1. Both parts. The model of step 1 (64.47), now on the clock.
2. Kind part only (`SPOT_PARTS=2`): nothing has to go to the host before the pass.

Line: **64.3 or more on the open half at 4.27 minutes or less is "ahead at the 4-minute
mark"** (the transformer: 64.28 at 4.27). Expected for run 1: 64.3 to 64.6, and the time
over the line, about 5 to 6 minutes: counting 45 s, tables 29 s, and per counter the longer
of the card's pass (not known; 30 to 60 s is my guess) and the word part on 7.65 cores
(about 90 s, from step 1's processor seconds). If so, run 2 says what the kind part alone
is worth in less time, and the word part is the next thing to speed up or thin out.

**Hidden layer, line 1 (23:01 UTC): passed.** Kind part only, 399 kinds, held-out bits per
word (counter alone 7.4523), each quarter a different quarter of the 9.8M words, so four of
them are one pass over the text:

| | first quarter | second | third | fourth |
|---|---|---|---|---|
| rows alone (in batches) | 7.2964 | | | |
| rows and 128 hidden units | 7.2774 | 7.2376 | 7.2125 | 7.1943 |
| 128 hidden units, no rows | 7.2902 | 7.2544 | | |

The line was 7.295 after the first quarter. After the whole text the kind part with the
hidden layer stands at 7.194; the spotter of this evening, kind part and word part
together, had 7.203 after its pass. On 4 cores a quarter takes 82 s with the rows and 48 s
without. Two runs of the grid (512 units; a larger step) were lost to the memory limit when
I ran a second job beside them; they are run again after the exam look.

**Hidden layer, line 2 (23:12 UTC; one look at the open half): 61.18 with the kind part
alone, against 59.87 for the rows alone and 58.51 for the counter. The line was 60.6.**
One counter of 399 kinds, 9.8M words, 128 hidden units next to the rows, two passes
(289 s and 293 s by the clock on 4 cores). For scale: the spotter of this evening with
both its parts had 60.80 on this counter.
- Held-out bits per word: 7.1936 after the first pass, 7.1862 after the second. As it
  learned, the second pass went from 5.08 to 4.83 bits per kind: it is learning the text
  by heart (the left-out sighting protects the counter's counts, not the net's own
  weights), so a second pass over 9.8M words buys little. More text should buy more.
- The four adjective families: 59.8 to 62.2, 53.4 to 58.8, 60.0 to 63.2, 54.2 to 63.0, a
  mean of +4.95 where I asked for +5. So the hidden layer does not fix them either; they
  move about as much as with the rows alone. That part of my reading was wrong.
- Up most against the counter: adjective_1 +8.8, sentential negation scope +7.0, ellipsis 2
  +7.2, distractor relative clause +7.4, only scope +7.6, matrix question licensor +7.0.
  Down: determiner-noun irregular 1 and 2 by 3.6 and 2.8, gender 2.6, npi_present_1 4.0.
- Not moved, as expected without the word part: herself/themselves (42.8 to 46.2; the two
  words are of one kind), "only" as licensor.
Numbers: `runs/deep_128_1_2.json`. Next: the same on the card on 100M words, with the word
part beside it.

**Pod, step 2, result (runs 22:51 to 23:13 UTC; written 23:19): the line is not met.** Both
runs clean, commands as written. Open half, counters added one after another:

| | on the race clock | without | with the spotter |
|---|---|---|---|
| run 1 (both parts), 399 kinds | 2.59 min | 61.28 | 63.39 |
| run 1, + 199 kinds | 4.81 min | 62.63 | 64.47 |
| run 1, + 299 kinds | 7.37 min | 62.24 | 64.19 |
| run 2 (kind part only), 399 kinds | 1.52 min | 61.98 | 62.35 |
| run 2, + 199 | 2.63 min | 62.17 | 62.52 |
| run 2, + 299 | 3.88 min | 62.21 | 62.60 |

The transformer: 64.28 at 4.27 minutes. Run 1 has 63.39 inside the mark and 64.47 half a
minute after it. What the runs say:
- **At 100M words the exam points are in the word part.** The kind part alone adds 0.39
  (three counters) where both parts add 1.95, though it carries most of the gain in bits
  per word (0.265 of 0.339). At 9.8M words the kind part alone added 1.36 on one counter.
  I had put the evening's work on the kind part (the card, the hidden layer) on the
  strength of the 9.8M numbers; for the exam at this size that was the smaller half.
- **The word part is the slow side**: 117 to 137 s per counter on 7.65 cores (I had said
  90), the kind part on the card 56 to 70 s alone and 72 to 85 s beside the word part. The
  card is 43 to 64% busy: one thread feeds it and is the limit, not the card.
- **The third counter no longer pays**: 64.47 with two, 64.19 with three.
- **The same counters do not score the same from run to run** (same seed and text): a
  single counter by up to 1.2 points, three together by about 0.5 (62.11, 62.57, 62.24,
  62.21 over four runs). The sorting into kinds on the card is not repeatable. So step 1's
  0.17 over its line was inside the noise, and "ahead" needs a margin of half a point or
  several runs.
Numbers as reported: `runs/spot_race_a40r.json`, `runs/spot_race_a40k.json`.

## Fewer words re-weighed per kind, and the word part with the hidden layer (written 23:22 UTC)

The word part re-weighs the T most frequent words of the kind and has to look up the
counter's share of each of them; that is its cost. One counter of 399 kinds, 9.8M words,
word part only, open half (58.51 by the counter) and processor seconds of the pass:

| T | open half | seconds | held-out bits |
|---|---|---|---|
| 64 (as run so far) | 59.41 | 96 | 7.4133 |
| 32 | 59.41 | 72 | 7.4165 |
| 16 | 59.48 | 54 | 7.4210 |
| 8 | 59.39 | 43 | 7.4268 |

(Four looks at the open half; T was not picked on it beforehand, so 16 is a choice made on
the exam and its 0.07 is nothing. What the table says is that the exam points of the word
part are in a kind's few most frequent words; T = 16 costs 0.008 bits and saves 44% of the
time.) Almost all of the word part's gain is three families: herself/themselves +22.6,
"only" as licensor +21.0, c-command +17.6.

Since the points are in the word part, it gets the hidden layer too: the same hidden
numbers as the kind part, and per kind a table from them to its top words
(`spot_card.learn_both`, `tests/deep2.py`). The counter's shares are looked up on the cores
once per word (`spot.word_base`) and handed over; the weights are learned in batches.

Line, one counter of 399 kinds, 9.8M words, one pass, both parts, T = 16: the rows alone
gave 60.80 this evening, the hidden layer on the kind part alone 61.18. **62.0 or more with
the hidden layer on both parts is a gain worth taking to the pod; under 61.5 the hidden
layer adds nothing to the word part.** Run beside it: hidden layer on the kind part only,
rows for the word part, to see which part the gain is in. Expected: 62.2 and 61.9.

**Result (run 23:34 to 23:50 UTC; `runs/deep2_128_16_4_11.json`, `_10.json`): 61.51 with the
hidden layer on both parts, 61.64 with it on the kind part only. The hidden layer adds
nothing to the word part.** Two more looks at the open half.

| one counter of 399 kinds, 9.8M words, one pass, T = 16 | open half | held-out bits | learning, s by the clock (4 cores) |
|---|---|---|---|
| the counter | 58.51 | 7.4523 | |
| rows alone, both parts (earlier this evening, T = 64, word by word) | 60.80 | | |
| hidden layer on both parts | 61.51 | 7.1743 | 417 |
| hidden layer on the kind part, rows for the word part | 61.64 | 7.1617 | 354 |

- The first run sat on the lower line (61.5) and the run without the word part's hidden
  table is above it on both measures, so the table from the hidden numbers to a kind's top
  words is dropped. As it learned, the word part's bits were the same to the fourth place
  with and without it (2.0017 and 2.0017 in the third quarter).
- I had expected 62.2 and 61.9. Both came in lower, and the order is the other way round.
- Against the rows alone the hidden layer on the kind part is worth +0.84 here. At 100M
  words the kind part is the smaller half of the gain, so this may be worth less there.
- (The first try at 23:22 learned and then stopped in the scoring: the held-out text has
  words the counter never saw, and the card's word part looked up their place in a table
  that ends at the last seen word. They now get "no place", as on the slow path.)

Where the 17-minute transformer is still ahead of this (one counter, 9.8M words, hidden
layer on both parts; the transformer's numbers are from the hidden half, so two points of
noise each): "only" as licensor 52.8 against 96.6, the missing noun (ellipsis_n_bar_2) 51.2
against 79.8, case of the reflexive 45.0 against 73.4, "ever" after a negation
(npi_present_2) 36.8 against 64.6, this/these across an adjective 59 to 62 against 79 to 86,
the noun that only looks like the subject 39.4 against 62.6. Still one word answering to
another at a distance. Where the counter is ahead by ten or more: islands, the echo
question, "no" scope, irregular nouns.

## Pod, step 3: both parts of the spotter on the card (written 00:00 UTC, 3 December)

`pod/spot_race2.py`: per counter the cores only look up the counter's shares for the word
part, a million words at a time, and the card learns both parts from them in batches of
16,384 words, 16 top words per kind. Checked in the cloud before it goes: it runs end to
end on 3M words in three settings; on a quarter of the 9.8M words batches of 16,384, 8,192
and 2,048 give 7.2831, 7.2825 and 7.2825 held-out bits (the first batches are small and
double, otherwise a weight that a whole large batch pushes one way takes one far too long
step: without that the kind part got worse as it learned). What is not known: whether the
word part learned in batches and from 16 words per kind keeps its +1.6 at 100M words, and
how fast the card is with both parts on it.

Two runs, 100M words, counters of 400 and 200 kinds, every 4th word, one pass, race clock
as in step 2:

1. rows alone (`a40j`);
2. the same with 128 hidden units on the kind part (`a40jh`).

**Line for the 4-minute mark (transformer 64.28 at 4.27 minutes): 64.3 or more within 4.27
minutes in either run meets it. Because the same counters differ by about half a point
from run to run, "ahead" is only said at 64.8 or more, or when a second run of the same
setting is also at 64.3 or more.** Under 63.8, or over 4.27 minutes, the mark is missed.
Expected: run 1 at 64.0 to 64.6 in 3.3 to 3.9 minutes; run 2 0.2 to 0.5 higher and 10 to
25% slower. The 17-minute attempt (four passes, so every word once) is set after these
two, from their seconds.

## The spotter's step, looked at on the exam (written 00:02 UTC)

The rows' step (0.05) and the floor of its history (1) were chosen on held-out bits. Bits
are decided by the frequent rows. The families where the transformer is ahead hang on rows
that fire rarely ("only" earlier in the sentence and now a word of the kind of "ever"), and
with a floor of 1 a rare row moves by 0.05 times its push and no faster. While the pod
runs step 3: one counter of 399 kinds, 9.8M words, a quarter pass (what the pod's 4-minute
run does), both parts, rows alone, T = 16, batches of 16,384; step 0.05 or 0.15, floor 1 or
0.1. Four looks at the open half.

**Line: a setting 0.5 or more above the baseline (0.05, 1) on the open half, and no worse
than 0.01 bits on held-out text, goes to the pod as a run of its own. Less than that: the
step stays.** Expected: the floor of 0.1 gains 0.3 to 0.8, the larger step loses bits.

**Result (six looks at the open half; the cloud machine restarted at 00:05 in the middle,
the runs after it were started again): no setting meets the line. The step stays.**

| step, kind part | step, word part | floor | open half | held-out bits |
|---|---|---|---|---|
| 0.05 | 0.05 | 1 | 59.83 | 7.2831 |
| 0.05 | 0.05 | 0.1 | 60.08 | 7.3067 |
| 0.15 | 0.15 | 1 | 60.44 | 7.3709 |
| 0.15 | 0.15 | 0.1 | 60.47 | 7.4818 |
| 0.05 | 0.15 | 1 | 60.16 | 7.3080 |
| 0.05 | 0.4 | 1 | 60.08 | 7.4708 |

(The counter alone: 58.51 and 7.4523. The last two rows were added after the first four:
a step of its own for the word part, `SPOT_WLR`.) Larger steps do raise the exam, by 0.3 to
0.6, and every one of them costs more than 0.01 bits; two end worse than the counter on
held-out text. The exam and the bits pull apart again: the exam likes the rare rows loud,
the bits pay for the noise in the common ones. I had expected the floor to gain 0.3 to
0.8 (it gained 0.25) and was right that the larger step loses bits. Also seen: a quarter
pass gives 59.83 where the whole pass gave 60.80, so at this size reading four times as
many words is worth a point.

## Pod, step 3: result (run 00:02 to 00:15 UTC; `runs/spot_race2_a40j.json`, `spot_race2_a40jh.json`)

**Not met, by 0.05: 64.25 at 2.59 minutes with the hidden layer on the kind part; 63.21 at
2.15 minutes with the rows alone (under 63.8: missed).** Both runs ended clean, nothing
changed on the pod.

| | race clock | two counters | with the spotters | gain | held-out bits |
|---|---|---|---|---|---|
| rows alone (`a40j`) | 2.15 min | 61.53 | 63.21 | +1.68 | 8.1855 to 7.8679 |
| 128 hidden units on the kind part (`a40jh`) | 2.59 min | 61.87 | 64.25 | +2.38 | 8.1857 to 7.8098 |

- **The time is solved.** Both parts of a counter's spotter are learned from 25M words in
  47 and 34 s (rows) or 59 and 45 s (hidden layer), against 121 and 117 s in step 2. The
  card is about 90% busy and did not wait for the cores. 127 and 101 seconds of the 4.27
  minutes were not used. I had expected 3.3 to 3.9 minutes.
- **The score of the rows alone is lower than in step 2** (63.21 against 64.47), on
  counters that themselves came out lower (61.53 against 62.63 without the spotter; the
  400-kind counter's 60.99 is the lowest of six runs). The gain is +1.68 against +1.84:
  batches and 16 words per kind cost little. I had expected 64.0 to 64.6.
- **The hidden layer is worth more here than in the cloud**: +1.04 on the score, +0.70 on
  the gain (expected 0.2 to 0.5), for 20% more time. "only" as licensor 56.0 against 92.0,
  but its base also differs (30.8 against 50.2), so part of that is the counters.
- The counters' own run-to-run spread (two together: 61.53, 61.87, 62.14, 62.17, 62.63) is
  as large as the differences I am trying to read. Two settings of the spotter have to be
  compared on the same counters.

Still behind the 17-minute transformer by the most, with the hidden layer: the missing
noun 58.6 against 79.8, "ever" after a negation 44.6 against 64.6, extraction out of a
coordination 40.0 against 56.4, case of the reflexive 58.2 against 73.4, gender 54.4
against 69.2.

## Pod, step 4: the unused 100 seconds, on the same counters (written 00:21 UTC)

`SPOT_KINDS=<name>` keeps the sorting into kinds of a run and later runs use it again (its
seconds stay on the clock as measured), so that settings are compared on the same two
counters. Four runs, 100M words, counters of 400 and 200 kinds, 128 hidden units on the
kind part unless said:

- `a40c0`: every 4th word, one pass (as `a40jh`; makes the sorting);
- `a40c1`: every 5th word, two passes (40M words per counter; about 3.6 minutes);
- `a40c2`: 512 hidden units, every 4th word, one pass;
- `a40c3`: every word, one pass (100M words per counter; about 8 minutes): what reading
  everything buys, for the 17-minute mark.

**Line: `a40c1` or `a40c2` is a better use of the time if it is 0.3 or more above `a40c0`
on the same counters and inside 4.27 minutes. The best of the three is then run three
times with fresh sortings, everything on the clock; the 4-minute mark is met if the mean
of the three is 64.3 or more and every run is inside 4.27 minutes, and "ahead" is said
only at a mean of 64.8 or more.** Expected: c1 +0.3 to +0.6, c2 +0.1 to +0.4, c3 +0.6 to
+1.2 over c0 (so about 65 at 8 minutes: still under the 17-minute transformer's 66.19).

## More text than the card holds: heaps, and runs seen once left out (written 00:42 UTC)

The race stopped at 100M words because the card was full, and "more text" was the one thing
never measured (RACE.md, correction of 20:04). With the spotter learned in under a minute
per counter there is time for it now, so the count has to fit.

- **Heaps** (`fast.Words(sym, parts=…)`, `Words.big`): the sightings of a level are dealt
  into heaps by their context (the words before the last one). Every run and every context
  is whole inside one heap, so a heap is counted exactly as the whole level was, and only
  one heap is sorted at a time. The kinds' counts are sorted a piece of the text at a time
  and the pieces merged (`level_in_pieces`).
- **Forgetting** (`forget=(3, 4, 5)`): the test of 20:30 only switched the first discount
  to 1 on a full table. Now the table really leaves the runs out. Kept: runs counted twice
  or more, and every context the look-up of such a run passes through (its own context and
  the shorter endings of it). That second part matters: a context whose followers were all
  seen once passes its whole count down, but the look-up stops at a context it does not
  find, and a longer kept run behind it would never be reached.
- Leave-one-out (the spotter learns on counted text): a run of the counted text that the
  table does not hold was seen once (`spot.loo_chain`).

**Checked (`tests/big_same.py`): 3M words with 100 kinds in 4 heaps, and 9.8M words with 400
kinds in 5 heaps.** In heaps and pieces every table is identical to the one sort (exact
words of every length, sums over a kind, kinds after kinds, counts of counts). With
forgetting the word table has 16% of its entries (3.73M of 23.2M) and the sums over a kind
12%; held-out scores against the full table with the switch differ by at most 3.6e-15 bits
on a word, and the word part's shares, with and without leave-one-out, by exactly 0.
The pod script takes it as `SPOT_HEAPS`, `SPOT_FORGET`; `SPOT_SORT_FROM` sorts the words
into kinds from the first so many words and `SPOT_READ` lets the spotter read only the
first so many, so that the card holds one text-long layout less.

**Line for the first run above 100M words (pod, a stream of 300M words; same sorting into
kinds for both runs, made from the first 100M words; spotter with 128 hidden units reading
every 4th of the first 100M words in both):** counting all 300M words (4 heaps,
forgetting) against counting the first 100M (as until now).
- Two counters without the spotter: **+0.8 or more = text still pays as it did (+1.2 per
  3.3 times so far, forgetting cost 0.1 at 9.8M words); under +0.4 = the gain from text has
  flattened**, and the 17-minute mark is not reachable this way.
- With the spotter, on the race clock: 65.0 or more inside 4.27 minutes would put
  counting clearly ahead at the 4-minute mark (transformer 64.28 from 100M words; text is
  free under the rule of equal cost).
Expected: +1.0 without the spotter, 65.2 with it at about 3.5 minutes.

**Two more changes for the run above 100M words (00:54 UTC), both checked to give the same
numbers.**
- The card's layout for the kind part (`spot_card.Lay`) listed a context's followers from
  the text it was given. Over a prefix it would miss followers seen only later, and the
  guesses would not sum to 1 against the full counts. It now lists them from the counts
  (`Kinds.far`): identical to the old layout over the whole text, same guesses on a prefix.
- The kinds' table grows nearly with the text and forgetting does not shrink it (at 30M
  words 50.7M entries for 400 kinds, against 72M for the word table without forgetting;
  about 350M expected at 300M words). Moving it to the host held it twice on the card.
  `fast.merge_pack` sorts a range of keys at a time (every block is in key order, so a range
  is a slice of each) and moves one field at a time. `tests/big_same.py` says ALL
  THE SAME, and the pod script on 3M words gives the same scores to the last digit
  (55.47 and 56.06, 8.1531 and 8.2245 bits).
If the card still runs out at 300M words, the run is repeated at 200M and the log says so.
The pod script now writes the most the card held in each stage (`card_gb_by_stage`) and the
host's peak, so that a run that does not fit says where.

**Pod, step 4, result (runs 00:26 to 01:00 UTC; written 01:05).** Four settings on the same
two counters (sorting kept as `s4`; without the spotter 62.27 together in all four, every
family identical). 100M words, 128 hidden units on the kind part unless said.

| run | spotter reads | race clock | with the spotter | against c0 | held-out bits |
|---|---|---|---|---|---|
| a40c0 | every 4th word, one pass (25M) | 2.65 min | 64.04 | | 7.8133 |
| a40c1 | every 5th word, two passes (40M) | 3.77 min | **64.71** | +0.67 | 7.7701 |
| a40c2 | every 4th word, 512 hidden units | 3.26 min | 63.96 | -0.08 | 7.7910 |
| a40c3 | every word, one pass (100M) | 7.55 min | **65.29** | +1.25 | 7.7072 |

- **By the line: two passes are the better use of the 100 seconds** (+0.67, line 0.3, inside
  4.27 minutes). Expected +0.3 to +0.6 at 3.6 minutes: a little better and a little slower.
- **512 hidden units do not pay** (expected +0.1 to +0.4): fewer bits on held-out text
  (7.7910 against 7.8133) and nothing on the exam, 37 seconds slower. The exam's points come
  from reading more words, not from a wider layer.
- **Every word read: 65.29 at 7.55 minutes** (expected +0.6 to +1.2 at about 8 minutes).
  Against the transformer at the same minutes (64.49 at 8) that is 0.8 ahead; against its
  17-minute score (66.19) 0.90 short with 9.5 minutes unused.
- Words read against score on these counters: 25M 64.04, 40M 64.71, 100M 65.29.
- The clock's own noise: the same tables took 9.0 to 12.0 s to reach the host, shared
  counting 6.9 to 8.1 s. About 4 s, against a40c1's 30 s of margin.
- Family by family against the 17-minute transformer, a40c3: behind on families worth 3.94
  points of the mean, ahead on families worth 3.04. Furthest behind: ellipsis_n_bar_2
  (58.8 against 79.8), coordinate_structure_constraint_object_extraction (38.2 / 56.4),
  npi_present_2 (47.8 / 64.6), determiner_noun_agreement_with_adjective_1 (73.8 / 86.2),
  npi_present_1 (40.8 / 52.8), anaphor_gender_agreement (57.6 / 69.2). The same families as
  before: far words.
- One run each. 64.71 is above the transformer's 64.28 at 4.27 minutes, but by the rule set
  before step 4 "ahead" is said only on the mean of three fresh runs.

**Pod, step 5 (sent 01:05 UTC), three parts, lines as already written.**
- **A, the 4-minute mark.** First a40c0 again on the code as it is now (`a40c0r`: the tables
  go to the host differently and the layout is made from the counts, so the counters must
  again score 62.27 with every family the same; it also shows how much the spotter alone
  moves between two runs on identical counters). Then a40c1's setting three times with
  fresh sortings (`a40f1` to `a40f3`, seeds 1 to 3, everything on the clock). Line of 00:21:
  met if the mean is 64.3 or more and every run is inside 4.27 minutes; "ahead" at 64.8 or
  more. Expected: mean 64.5 to 64.7 (62.27 was a usual score for the two counters, they
  have run from 61.53 to 62.63): met, not ahead.
- **B, more text.** Line of 00:42. One change to what was written there: the sorting into
  kinds and the spotter's reading use the first 99M words (not 100M), because the kept
  sorting is named by the words it was made from and the 100M-word run holds 99,999,995
  words; with 99M both runs load the same file. Runs: `a40d100` (first 100M words of the
  300M-word stream), `a40d300` (all 300M in 4 heaps, runs seen once left out; 200M if the
  card or the host runs out), `a40d100f` (100M with runs left out: the cost of forgetting
  by itself).
- **C, the 17-minute mark at 100M words:** every word read twice on the `s4` counters
  (`a40e`). Expected 65.6 to 65.9 at about 14 minutes (words read against score above: about
  +0.6 per doubling), so **not expected to reach 66.19 from 100M words alone**. 66.2 or
  more inside 17.03 minutes would meet the mark on one run. The run for the mark is designed
  from B and C: text counted, words read, passes.

**The spotter can read a text of any length, also text that was not counted (01:16 UTC).**
The card's layout for the kind part kept arrays as long as the text read (the item one and
two back, where the contexts of 3 and 4 kinds are in the lists, the word's own counts: 32
bytes a word, and the text and the sentence starts as 64-bit numbers on top). Reading all
of 300M words would not fit beside the counts. `spot_card.Lay2` keeps nothing per word:
when a batch comes, the contexts of its words are hashed and searched in the contexts in
order. The sentence starts are a short list and a search (`Starts`), the text stays 32-bit.
- `tests/lay_same.py` (3M words, 100 kinds): the guess for every kind is identical to the
  old layout at 73,170 places of the whole text and 65,755 of its first part, with and
  without the sighting left out (largest gap 0). On held-out text, which the counter never
  counted, it matches the host's scorer to 3.6e-15 bits. One pass of the joint learner with
  each layout gives the same bits and the same weights.
- The pod script with either layout (`SPOT_LAZY=0` is the old one): same scores to the last
  digit on 3M words (56.76 and 57.26, 8.1403 and 8.0732 bits).
A context that was never counted is simply not there, so the same layout serves text beyond
the counted text; the script does not offer that yet.

**One counter instead of two (line written 01:20 UTC, before the runs; added to step 5 as
part D).** Read off step 4: the counter with 199 kinds scored with its own spotter 64.76
(40M words read) and 64.96 (100M words read) alone, against 64.71 and 65.29 for the pair,
and its spotter reads 100M words in 172 s (the 399-kind one in 222 s). Alone it would have
needed about 1.8 and 3.4 minutes. So the second counter buys +0.3 for 4 minutes, and the
same minutes spent on reading buy more if the trend of step 4 holds (about +0.6 for twice
the words read). The transformer reads 26M words a minute; one spotter on 199 kinds reads
35M a minute on top of what the counter knows.
- `a40g0`, the 4-minute design: one counter (200 kinds, sorting `s4`), every 5th word, six
  passes (every word once and a fifth of them again, 120M words read). Expected 64.9 to 65.1
  at about 3.95 minutes. **The better 4-minute design if 64.9 or more inside 4.27 minutes**
  (the pair on the same sorting: 64.71); then it is run three times with fresh sortings.
- `a40g1`, the 17-minute mark at 100M words: the same counter, every word, five passes
  (500M words read, about 14.9 minutes). The passes after the first read the same words
  again, which has not been measured on the pod (a40c1's two passes were over different
  words). If reading again counted like new words it would give about 66.3; I expect less:
  65.6 to 66.2. **66.2 or more inside 17.03 minutes meets the mark on one run.**

**The pod script can let the spotter read on past the counted words (01:26 UTC).**
`SPOT_READ` larger than the counted words, and `SPOT_READ_FROM`: the stream's text after the
counted part, up to the held-out end, read with nothing left out of the counts (there is
nothing of it in them). Counting the kinds also got lighter (`fast.Views`: a 32-bit floor
made a piece at a time, the text kept as it comes; 12 bytes a word less; same counts,
checked against the code before).
Cloud, 3M words counted, 100 kinds, 64 hidden units, every 4th word (a smoke test, the
numbers are small-text numbers): reading the first 1.5M words 57.26 (as before the change,
to the last digit); reading all 6M of which 3M were not counted 57.58, held-out 7.8657 bits
(8.0732); reading only the 3M that were not counted 57.23, 7.9012 bits. The counter alone:
56.76, 8.1403.

## Rows for the sentence's first places (line written 01:29 UTC, before the run)

Against the 17-minute transformer the pair of step 4 (a40c3, 65.29) is ahead on islands and
extraction (+1.03 points of the mean) and behind on words that depend on a far word:
anaphors and principle A (-0.58), verbs agreeing with their subject (-0.46), noun ellipsis
(-0.40), "ever/any" (-0.31). Those are also what the transformer learned between its 4th
and its 17th minute (anaphor gender 57.6 to 69.2, principle A c-command 63.8 to 73.0).

What the spotter sees of a far word: its kind and itself at a fixed distance up to 8 places
back, and "it stands somewhere earlier in the sentence". What it cannot see is which of the
earlier words is the subject. In English the subject stands at the start. So: **rows for
the kind and the word at each of the sentence's first four places** (`spot_card.rows`, see
bits 16 and 32), for both parts, wherever the word being guessed is. "The sister of the
boys likes": the row "second word of the sentence is a singular noun" can push the verb.
Known kind of feature (position from the start), cheap: at most 8 more rows a word.

**Test (cloud, the standing one: one counter with 399 kinds, 9.8M words, one pass of every
word, 128 hidden units on the kind part; without these rows 61.64 on the open half and
7.1617 bits, counter alone 58.51 and 7.4523):** the same run with the rows. Same counter,
no noise from the sorting. **Kept if the exam rises by 0.3 or more (61.94) and the bits do
not get worse (7.1617 or less); the gain should sit in subject-verb agreement, anaphors and
principle A.** Expected: +0.3 to +0.8, and I would not be surprised by nothing: at 9.8M
words these families may be short of text more than of rows.

**Result (01:37 UTC): not kept.** With the rows 61.82 and 7.1683 bits, without 61.64 and
7.1617: +0.18 on the exam where the line was +0.3, the bits 0.0066 worse where the line was
no worse, and the pass 9% slower (387 s against 355 s). The families it was meant for moved
a little the right way (subject-verb agreement +0.4 over 6 families, anaphors and principle
A +0.5 over 9, "ever/any" +2.3 over 7), others lost (determiner and noun -0.4, islands
-0.3). Too small to tell from the exam's own grain at this size. The rows stay in the code
as see bits 16 and 32, off. Expected +0.3 to +0.8: wrong on the high side.

## The hidden layer's step with the pod's large batches (line written 01:38 UTC, before the runs)

On the pod a batch is 16,384 words, so 25M words read are 1,526 steps of the hidden layer
(Adam, step 0.002, chosen in the cloud with batches of 2,048). Words read are what buys
points, so a hidden layer that learns faster per word would be worth minutes. **Test
(cloud, the standing one, but with batches of 16,384: one counter with 399 kinds, 9.8M
words, one pass of every word, 128 hidden units on the kind part): hidden step 0.002, 0.006
and 0.012 on the same counter.** A larger step goes to the pod (paired, on kept sortings)
if it gains 0.3 or more on the exam with the bits no worse than at 0.002. Expected: +0.1 to
+0.4 at 0.006, and 0.012 no better than 0.006.

Also read off the two cloud runs of 23:40 (hidden layer on both parts against on the kind
part only, 61.51 against 61.64): with the layer on the word part too, anaphor gender is
48.2 against 39.4, anaphor number 75.8 against 69.6, npi_present_1 40.4 against 36.6. That
is the one place where what is learned for one kind of word (she or he after a name) can
carry over to another (herself or himself). The mean did not gain at 9.8M words, so it was
left off on the pod and never measured there. It goes into the next pod step as a paired
run on the kept sorting.

## Which rows earn their time (line written 01:39 UTC, before the runs)

A word has about 33 rows: a bias, where the sentence began, the kind and the word at each
of 8 places back (16 rows), and each kind and each word anywhere earlier in the sentence
(the rest). The pass's time goes with the rows, and words read per minute is what buys
points. Never taken apart. **Test (cloud, the standing one with batches of 2,048: 61.64 and
7.1617 bits with all rows, 355 s):** without "anywhere earlier" (see 3), with only the
kinds anywhere earlier (see 7), with only the words anywhere earlier (see 11), and all rows
but only 4 places back. **A set of rows can go if without it the exam stays within 0.15 and
the bits within 0.005 while the pass gets 15% faster or more.** Expected: "anywhere earlier"
is where the far words come from and cannot go (more than 0.5 lost); 4 places back instead
of 8 loses little, because the counter itself already looks 4 back.

## One counter: 65.28 at 4.06 minutes; reading the same words again buys nothing (01:48 UTC)

**Part D (pod, 01:22 to 01:44 UTC), one counter with 199 kinds on the kept sorting `s4`
(61.63 without the spotter, to the last digit as in step 4):**

| run | spotter reads | race clock | with the spotter | held-out bits | bits as it learned, kind / word |
|---|---|---|---|---|---|
| a40g0 | every 5th word, six passes (120M reads: every word once, a fifth twice) | **4.06 min** | **65.28** | 7.8884 | 4.4055 / 3.0036 |
| a40g1 | every word, five passes (500M reads) | 14.51 min | 64.95 | 7.9036 | 4.2447 / 2.9341 |
| (a40c3's second counter) | every word once (100M reads) | (3.4 min alone) | 64.96 | 7.8911 | 4.4399 / 3.0172 |

- **a40g0 meets its line** (64.9 or more inside 4.27 minutes; the pair on the same sorting
  64.71 at 3.77): 65.28 at 4.06, a point above the transformer's 4-minute score, on one
  run. Expected 64.9 to 65.1 at 3.95 minutes. Its clock has 12 s of margin, the clock's own
  noise is about 4 s. It is run three times on the fresh sortings of part A (below).
- **a40g1 fails its line (66.2) and my expectation (65.6 to 66.2): 64.95, no better than
  one pass.** Four more passes over the same 100M words made the bits on that text fall
  from 4.44 to 4.24 and 3.02 to 2.93, and the held-out bits rise from 7.8911 to 7.9036.
  The spotter has some 400M weights and no brake: read again, it learns the text it reads
  rather than the language. "About +0.6 for twice the words read" holds for **new** words
  only. I had read a40c1's two passes as passes over the same words; they were over
  different words.
- So the 17-minute mark is not reached by reading 100M words longer. The spotter needs new
  text, and reads 35M words a minute: 300M in about 8.6 minutes, 550M in 16.
- Part C (the pair, every word twice) would only say the same again: dropped.
- The card held at most 17.5 GB in these runs (kinds counted), the host 18.4 GB.

**Lines for the next runs, written before them (01:48 UTC). All with one counter of 200
kinds, 128 hidden units on the kind part, on the 300M-word stream and the sorting `s5` of
part B (made from the first 99M words), code as of this commit (the layout that keeps
nothing per word; the spotter may read on past the counted words).**

- `a40c0s`, a check of the new code on the old counters: as the second counter of a40c0
  (sorting `s4`, every 4th word). Without the spotter 61.6328 to the last digit; with it
  63.9 to 64.1 and 7.988 bits, as a40c0 and a40c0r.
- `a40k0`: 100M words counted, every word of the first 99M read once. The base of the
  three (about 64.9 to 65.3 on `s4`).
- `a40k2`: 100M words counted, **the spotter reads all 300M** (the first 100M with each
  sighting left out, the other 200M were never counted). **New text for the spotter pays
  if a40k2 is 0.5 or more above a40k0.** Expected +0.7 (about 65.7), at about 9.1 minutes.
- `a40k1`: **all 300M words counted** (4 heaps, runs seen once left out) and read once.
  **Counting the text too pays if a40k1 is 0.5 or more above a40k2.** Expected +0.7 (about
  66.4), at about 9.6 minutes; part B's pair runs measure the same thing without the
  reading and come first.
- **The 17-minute mark is met on one run by any of these at 66.2 or more inside 17.03
  minutes.** It is then run three times on fresh sortings, and the transformer is run for
  its 16-minute budget on the 300M-word stream (`a40t300`), because by 17 minutes it has
  read 444M words, 4.4 times through its 100M, and new text may help it too. The claim
  stands against the better of its two 17-minute scores.
- **The 4-minute mark with one counter:** a40g0's setting on the three fresh sortings of
  part A (`a40g0f1` to `a40g0f3`, 100M-word stream). Same rule as for the pair: met at a
  mean of 64.3 or more with every run inside 4.27 minutes, "ahead" at a mean of 64.8 or
  more. Expected mean 65.0 to 65.3; one run over 4.27 minutes is possible (12 s of margin).

**01:51 UTC.** The cloud container restarted at about 01:46 and stopped the two test chains
(the hidden layer's step at batches of 16,384 was in its first run; the rows test had not
begun). Both restarted as one chain at 01:51, same commands, same lines. Nothing on the pod
was touched by this.

## The 4-minute mark: ahead on the mean of three fresh runs (02:05 UTC)

Part A on the pod, exactly as written (a40c1's setting: two counters of 400 and 200 kinds,
100M words, the spotter reads every 5th word in two passes, so 40M different words;
everything on the clock, also the sorting; one run at a time).

| run | sorting | two counters alone | with the spotter | held-out bits | minutes |
|---|---|---|---|---|---|
| a40f1 | fresh, seed 1 | 61.62 | **65.05** | 8.1840 to 7.7670 | 3.73 |
| a40f2 | fresh, seed 2 | 61.81 | **65.07** | 8.1803 to 7.7642 | 3.71 |
| a40f3 | fresh, seed 3 | 62.53 | **65.18** | 8.1821 to 7.7671 | 3.73 |
| mean | | 61.99 | **65.10** | 8.1821 to 7.7661 | 3.73 |
| transformer, one run | | | 64.28 | 7.68 | 4.27 |

- **Line of 00:21** (met at a mean of 64.3 or more with every run inside 4.27 minutes,
  "ahead" at 64.8 or more): mean 65.10, lowest run 65.05, slowest 3.73 minutes. **Ahead**,
  by 0.82, with 32 seconds unused. I expected 64.5 to 64.7 ("met, not ahead"): too low,
  because a40c1 on the sorting `s4` (64.71) was the weakest of the four runs of this setting.
- **The spotter evens out the luck of the sorting:** the counters alone span 0.91 over the
  three sortings (61.62 to 62.53), with the spotter 0.13 (standard deviation 0.07).
- **The check of the new code on the old counters** (`a40c0r`, sorting `s4`): without the
  spotter 62.27 with every family as a40c0; with it 63.98 against 64.04. And `a40c0s` on the
  code of 01:48 (the layout that keeps nothing per word): without the spotter
  61.632835820895515 to the last digit, with it 63.96 and 7.9889 bits. Both inside what was
  written. Two runs of the spotter on identical counters differ by about 0.1 on the exam.
- **By family against the 4-minute transformer** (my own count from the files): ahead in 36,
  behind in 31. Furthest behind: coordinate_structure_constraint_object_extraction 37.6
  against 54.0, ellipsis_n_bar_2 58.5 / 72.6, only_npi_scope 42.4 / 54.6, principle_A_case_2
  53.0 / 63.6. Furthest ahead: determiner_noun_agreement_irregular_1 88.3 / 73.0,
  adjunct_island 62.9 / 48.4, left_branch_island_echo_question 85.7 / 72.0.
- Held-out bits at this mark: 7.77 against the transformer's 7.68. The transformer still
  predicts the next word a little better at 4 minutes; the target was fixed on the exam.

**What is not yet fair, and the line for it (written before the runs).** Our side now has
three runs, the transformer's 64.28 is one run with seed 0, and nobody has measured how
much it moves between seeds. `gpt.py` gets a `--seed` option (default 0, nothing else
changed) and the pod runs the 4-minute budget twice more, seeds 1 and 2, same text and
settings (part H, `race4s1`, `race4s2`). **The mark becomes the mean of the transformer's
three runs. "Ahead at 4 minutes" stands if our mean is 0.5 or more above it with every run
of ours inside the slowest of its three clocks; "met" if our mean is above it at all; if
its mean is above 65.10 the claim is withdrawn.** Expected: its seeds within 0.4 of 64.28,
so the claim stands. The same holds for the one-counter design of part F.

## New text for the spotter, a small look in the cloud ahead of the pod (lines written 02:09 UTC)

The pod reaches this question (part E) in about an hour and a half. The cloud can give the
direction and the slope sooner, at a tenth of the size, with the pod's own script on the
processor: the first 45M words of the pod's stream, **10M words counted**, one counter of
200 kinds, one sorting kept for all runs (`cl`, sorted from the first 9.9M words), 128
hidden units on the kind part, every word read once unless said.

    FOLD_STREAM=pod FOLD_POD_WORDS=45000000 SPOT_KINDS=cl SPOT_SORT_FROM=9900000 SPOT_HIDDEN=128 SPOT_WHIDDEN=0 SPOT_READ=<end> python3 -W ignore pod/spot_race2.py 10000000 200 1 <name>

- `ck0`: reads the counted 9.9M words. The base.
- `ck2`: reads on to word 44.7M (34.8M words that were never counted).
- `ck2a`: reads on to word 20M. `ck0p4`: the counted 9.9M four times (as many reads as ck2).
- **Line: new text for the spotter pays at this size if ck2 is 0.5 or more above ck0 on the
  exam.** Expected +0.8 to +1.2 (2.2 doublings of words read), ck2a in between, and ck0p4
  within 0.2 of ck0 (on the pod five passes over the same words bought nothing).
- What it cannot say: the counter at 10M words is far weaker than at 100M, it is one
  sorting, and here the new text is of the same mix as the counted text while on the pod
  the words from 100M on are all Wikipedia. It decides nothing for the pod. It tells early
  whether a stream longer than 300M words is worth building there.
- Then the hidden layer's step in the same script (`SPOT_HLR` 0.006 and 0.012 against
  ck0's 0.002), line as written at 01:38: a larger step goes to the pod at +0.3 on the exam
  with the bits no worse.

**A fact about the cloud container, learned twice tonight:** it is put to sleep a few
minutes after a turn of mine ends, and whatever was running in it is gone when it wakes
(01:45 and 01:56). Cloud runs only live while I wait for them. The chains of 01:38 and
01:51 gave nothing; this one I wait for.

## The 4-minute mark with one counter: ahead as well, 65.36 on three runs (02:44 UTC)

Part F on the pod: a40g0's setting (one counter of 200 kinds, 100M words, every 5th word in
six passes, 120M reads) on the three sortings of part A, loaded from their files (without
the spotter each scores to the last digit what the 200-kind counter of a40f1 to a40f3
scored).

| run | sorting | counter alone | with the spotter | held-out bits | minutes | inside 4.27? |
|---|---|---|---|---|---|---|
| a40g0f1z | f1 | 61.94 | **65.14** | 7.8819 | 3.94 | yes |
| a40g0f2z | f2 | 61.59 | **65.51** | 7.8848 | 3.94 | yes |
| a40g0f3z | f3 | 62.38 | **65.42** | 7.8900 | 4.14 | yes |
| mean, the layout a40g0 ran on | | 61.97 | **65.36** | 7.8856 | 4.01 | |
| a40g0f1 | f1 | 61.94 | 65.39 | 7.8833 | 4.30 | **no, 1.8 s over** |
| a40g0f2 | f2 | 61.59 | 65.20 | 7.8828 | 4.33 | **no, 3.8 s over** |
| a40g0f3 | f3 | 62.38 | 65.52 | 7.8891 | 4.18 | yes |
| mean, the layout of 01:48 | | 61.97 | 65.37 | 7.8851 | 4.27 | |

- **What happened.** The runs first went out on the code of 01:48, whose layout keeps
  nothing per word and learns 7% slower (226 s against 211 s for the 120M reads). Two of the
  three came out over the clock. That slowdown was mine and not part of the setting the
  line names, so at 02:17 (the first over-time run was known, the others were not) I had
  all three repeated with `SPOT_LAZY=0`, the layout a40g0 itself ran on. Both sets stand
  here. The scores are the same on both layouts (new minus old +0.25, -0.31, +0.10).
- **Line of 01:48** (a40g0's setting; met at a mean of 64.3 or more with every run inside
  4.27 minutes, "ahead" at 64.8 or more), read on the three runs of a40g0's own layout:
  mean 65.36, lowest 65.14, slowest 4.14 minutes (7 s of margin). **Ahead**, by 1.08 over
  the transformer's one run. Expected 65.0 to 65.3. On the layout of 01:48 the same design
  does not hold the clock and would have to read about 6% fewer words.
- One counter gives +0.26 over the pair of part A (65.10 at 3.73 min) for 17 s more, and is
  the simpler machine: one sorting, one table of counts, one spotter.
- **Noise, now measured:** the spotter on identical counters moves by up to 0.3 on the exam
  between two runs (six pairs tonight: 0.06, 0.20, 0.14, 0.25, 0.31, 0.10), and three
  sortings spread 0.37 with it (0.79 without). A difference under 0.3 between two single
  runs says nothing. The clock itself moves by 9 s between runs of the same thing.
- By family against the 4-minute transformer: ahead in 37, behind in 30. Against the
  17-minute one: ahead in 27 of 67.
- Still owed for this mark: the transformer's two more runs at 4 minutes (part H, running
  since 02:39; it plans 8,741 steps where the race's run planned 8,643).

## Cloud: new text for the spotter pays at 10M words counted; the pod builds a longer stream (02:46 UTC)

| run | words counted | words the spotter read | counter alone | with the spotter | held-out bits |
|---|---|---|---|---|---|
| ck0 | 10M | the counted 9.9M | 59.32 | 61.58 | 8.7623 to 8.4703 |
| ck2 | 10M | on to 44.7M (34.8M never counted) | 59.32 | **63.28** | 8.7623 to 7.8601 |

- **Line of 02:09** (pays if ck2 is 0.5 or more above ck0): **+1.70**, met. I expected +0.8
  to +1.2. That is +0.78 a doubling of words read, with new words; the same counter, the
  same sorting. By family 36 go up and 31 down (most gained: left_branch_island_echo_question
  +22.0, superlative_quantifiers_2 +16.2, left_branch_island_simple_question +14.2; most
  lost: complex_NP_island -8.6, wh_island -7.4).
- **What it does not show.** The held-out end of this 45M-word stream is Wikipedia and the
  first 10M words are not, so part of the fall in bits (0.61) is the spotter meeting the
  kind of text it is then tested on. The same may hold for part of the exam gain. On the
  pod the counted 100M words already hold 55M words of Wikipedia, and the counter there is
  stronger. So: the direction is clear, the size on the pod is not. ck2a (reads on to 20M)
  and ck0p4 (the counted words four times) are running.
- One counter on 10M words whose spotter read 45M words (63.28) is above three counters on
  100M words without a spotter (62.1 to 62.5 in the race), on a tenth of the counted text.

**Change on the pod (sent 02:46, before its part B began).** One stream of 600M words in
place of 300M, so that one spotter can read for the whole 17 minutes (it reads about 33M
words a minute on the layout that reads uncounted text: 31 s + 1.84 s per million). The
first 300M words are the same text; parts B, E and G keep their counted words and lines.
Order: a40d100 (makes the sorting `s5`), a40k0, a40k2, **a40k3 (new: 100M words counted,
the spotter reads on to 500M, about 15.9 minutes)**, then a40d300, a40k1, a40d100f, then
the transformer for 16 minutes on the first 300M words and once more on all 600M.

**Lines for a40k3, written before it runs:** new text keeps paying beyond 300M words if
a40k3 is 0.3 or more above a40k2 (0.3 is what one spotter moves between two runs on the
same counters). **The 17-minute mark is met on one run at 66.2 or more inside 17.03
minutes**; then three fresh runs, and the claim stands against the best of the
transformer's 17-minute scores (100M, 300M, 600M words). Expected: a40k0 about 65.0, a40k2
65.8 to 66.2, a40k3 66.2 to 66.8. If a40k2 is under +0.5 over a40k0, new text does not pay
at 100M words counted, a40k3 will say the same, and the 17-minute mark is not reachable
this way.

**a40k3's clock, a rule fixed before the run (02:47 UTC).** In the cloud the spotter learned
about 20% slower per word on text that was not counted (35.9 s against 29.7 s per million
on the processor). If that holds on the card, 500M words do not fit into 17.03 minutes. So
a40k3 reads as far as a40k2's own speed on uncounted text predicts a clock of 16.4 minutes
or less, in steps of 10M words and at most 500M. If it still comes out over 17.03 minutes
it is reported as it is and not rerun to fit.

## The 4-minute mark made fair: the transformer's three seeds average 64.66 (02:52 UTC)

Part H on the pod: the race's 4-minute run twice more, seeds 1 and 2, the same text,
tokenizer (8000 pieces, 1.298 pieces a word), settings and budget.

| transformer run | seed | minutes | steps | exam | held-out bits |
|---|---|---|---|---|---|
| race4 (2 Dec) | 0 | 4.27 | 8,643 | 64.28 | 7.676 |
| race4s1 | 1 | 4.34 | 8,741 | 65.12 | 7.654 |
| race4s2 | 2 | 4.41 | 8,685 | 64.58 | 7.660 |
| mean | | slowest 4.41 | | **64.66** (standard deviation 0.43) | 7.663 |

**Line of 02:05** (the mark is the mean of its three runs; ahead at 0.5 or more above it
with every run of ours inside its slowest clock; met if above at all):

| ours, three runs each | mean | above 64.66 by | by the line |
|---|---|---|---|
| one counter (a40g0f1z to f3z, at most 4.14 min) | 65.36 | +0.70 | **ahead** |
| pair of counters (a40f1 to a40f3, 3.7 min) | 65.10 | +0.44 | **met, not ahead** (0.06 short) |

- **My expectation was wrong and the old mark flattered us.** I wrote that its seeds would
  stay within 0.4 of 64.28; seed 1 came out 0.84 higher. Seed 0 was the lowest of the three,
  so every "ahead by" written tonight against 64.28 was 0.38 too large. What I told João at
  02:06 ("ahead at 4 minutes", pair 65.10 against 64.28, with the note that its side was one
  run) is corrected to this table.
- How sure: the difference for one counter is 0.70 with a standard error of about 0.27
  (three runs a side, standard deviations 0.20 and 0.43). That is ahead by the line, and not
  a wide margin. Family by family the transformer's seeds move a lot (2.6 points per family
  on average; only_npi_licensor_present 84.2 / 74.2 / 55.2), ours less.
- In held-out bits the transformer is ahead at this mark: 7.66 against 7.89 (one counter)
  and 7.77 (pair).
- The pod ran light one-core commands of its own while these two runs trained; their
  clocks are 2 to 3% longer than seed 0's. Every run of ours the line is read on is also
  inside the fastest of the three clocks (256.0 s), so nothing depends on it.
- A slip in the report's copy of one number (wh_vs_that_with_gap of seed 2: 0.064, not
  0.046) was caught by the pod's own check against its files; the file here has 0.064 and
  its families average to the reported mean.

**Cloud, the in-between point (03:00 UTC).** `ck2a`, reading on to 20M words: 62.49 and
8.2303 bits. So with 10M words counted: 9.9M read 61.58, 20M read 62.49, 44.7M read 63.28
(+0.91, then +0.79 for a little over one doubling each). The slope holds over this range.
On text that was not counted the processor learns 24% slower per word (36.8 s against
29.7 s per million). `ck0p4` (the counted words four times) is not run: the pod has already
answered that at full size, and the hidden layer's step is the more useful test now
(`ck0h6`, `ck0h12`, started 03:00; line of 01:38).

## Rows for pairs of kinds: the line before the test (03:08 UTC)

With hundreds of millions of new words to read, the spotter can afford rows that need more
sightings. The counter knows the last four kinds exactly, but only as one whole context
(when that context is rare it falls back by dropping the farthest kind). A row for the
kind just before **together with** the kind d places back, d = 2 to 8, is what neither has:
"after this kind of word, with that kind of word five back" (`see` bit 64, `SPOT_SEE=79`;
seven more rows a word on about seventy; `rows` and `rows2` checked the same).

Cloud test, ck0's setting (10M words counted, 9.9M read, sorting `cl`): ck0 has 61.58 and
8.4703 bits. The exam moves by 0.3 between two runs of the same thing and the bits by
0.002, so the first reading is on the bits. **Line: the pairs are worth a long run (reading
on to 44.7M, against ck2's 63.28 and 7.8601) if the bits fall by 0.02 or more here; they go
to the pod if the long run is 0.3 or more above ck2 on the exam with the bits better.**
Expected: bits better by 0.02 to 0.04, exam +0.2 to +0.5.

**Cloud: the hidden layer's step with batches of 16,384 (03:15 UTC).** ck0's setting, one
run each on the same counters:

| step of the hidden layer | exam | held-out bits |
|---|---|---|
| 0.002 (ck0, the pod's setting) | 61.58 | 8.4703 |
| 0.006 (ck0h6) | 61.87 | 8.4655 |
| 0.012 (ck0h12) | 61.97 | 8.4724 |

Line of 01:38 (a larger step goes to the pod at +0.3 on the exam with the bits no worse):
0.006 is at +0.29 with the bits 0.005 better, 0.012 at +0.39 with the bits 0.002 worse.
**Not met; the pod's 0.002 stays.** Both gains are the size of what one spotter moves
between two runs. I expected +0.1 to +0.4 at 0.006: it is inside that, and it is too small
to tell from noise with one run.

**Cloud: rows for pairs of kinds do not pay (03:24 UTC).** `ck0s79`: 61.53 and 8.4671 bits
against ck0's 61.58 and 8.4703, and the pass took 29% longer (380 s against 294 s). Line
of 03:08 (worth a long run if the bits fall by 0.02 or more): 0.003. **Not met, not kept**
(the option stays in the code, off). I expected 0.02 to 0.04. With this, every change to
what the spotter is that was tried tonight has come out inside the noise: a wider hidden
layer, its step, the hidden layer on the word part, more top words per kind, rows for the
sentence's first places, rows for pairs. What moves it is how many new words it reads.

## Rare words as words seen before: the line before the test (03:24 UTC)

The kind part gives a word a row of its own (as "this word stood d places back") only if
it is among the 30,000 most frequent. Of the exam's 2,486 different words, 643 are rarer
than that in the 45M-word stream (6.2% of the exam's words as they run: smiled, blinked,
irritate, bothers, stuns, names with 's), and the stream on the pod, mostly Wikipedia, will
push such verbs further down. Those are the words whose own habits decide the families on
what a verb takes (transitive, causative, animate subject), where we are 6 to 8 points
behind. With 10M words read a rare word is seen too seldom for a row to learn anything;
with hundreds of millions it is not. It costs no time: the rows are worked out anyway and
only then dropped.

Test (`SPOT_MAXW=100000`, the long run: 10M words counted, reading on to 44.7M, against
ck2's 63.28 and 7.8601): **line: it goes into the pod's 17-minute design if the bits fall
by 0.01 or more and the exam is not more than 0.3 lower.** Expected: bits better by 0.01
to 0.03, exam +0.0 to +0.4. The table of rows stays at 2^20; if it crowds, that shows as
worse bits.

## A bug of mine cost the pod 35 minutes (03:47 UTC)

- The pod built the 600M-word stream in 348 s (600,201,261 words, 555.6M of them from
  1,171,259 Wikipedia articles; 3,461,863 spellings) and started a40d100, the first run
  with two counters on the code of 01:26 and after. Its second counter's feeder died:
  `r0`, where the spotter starts reading (added at 01:26), was used again further down for
  an exam result, so the second counter found a table where it expected a number. The main
  loop then waited on the feeder for ever, and the card sat idle from 03:00 to 03:35.
- Why it got through: every check of the new code I ran in the cloud, and the pod's check
  a40c0s, had one counter. Part A's pairs ran on the code before.
- Fixed here as on the pod (the exam results have names of their own), and a feeder that
  dies now hands its error to the main loop, which stops. Checked in the cloud with a pair
  on 3M words reading on to 4M: both counters run and score, exit 0.
- The pod restarted its queue at 03:36 with the same run lines. The first counter of the
  crashed run had come out at 61.96 alone and 63.82 with the spotter (400 kinds).
- Lessons: a change to the pod's script is checked with two counters and with one before it
  goes; nothing may wait without a limit on a thread that can die.

**Cloud: rows for rarer words make the bits better and the exam no better (03:57 UTC).**
`ck2m` (the 100,000 most frequent words get rows, against 30,000): held-out **7.8225**
against ck2's 7.8601, 0.038 better, the largest gain in bits of anything tried on the
spotter tonight. Exam 62.94 against 63.28, 0.34 lower. Line of 03:24 (into the pod's design
if the bits fall by 0.01 or more and the exam is not more than 0.3 lower): the bits say
yes, the exam is 0.04 past the limit. **By the line: not in.** The families it was meant
for did not move (transitive 67.8 to 69.6, intransitive 53.0 to 53.6, causative 52.0 to
52.2, animate subject 76.2 to 75.2). Once more the bits and the exam part ways: the rows
help to guess the next word after a rare word, which is not what the exam asks. (Its pass
took longer only because the check of the bug fix shared the cores.)

**Not run (03:58 UTC):** the test of which rows earn their time (line of 01:39; see 3, 4
places back, see 7, see 11). Its two starts died with the cloud container, and what it
could buy is small: 15% more words read in the same time is worth under 0.1 points at the
slope measured on the pod. Left open, not decided.

## Pod: new text for the spotter does NOT pay at 100M words counted (04:00 UTC)

Early word from part E (600M-word stream, one counter of 200 kinds on the first 100M words,
sorting `s5`, every word read once; full report after a40k3):

| run | the spotter reads | counter alone | with the spotter | minutes |
|---|---|---|---|---|
| a40k0 | the counted 99M | 61.74 | 65.21 | 3.75 |
| a40k2 | on to 300M (201M never counted) | 61.74 | 65.28 | 9.26 |

- **Line of 01:48 (new text for the spotter pays if a40k2 is 0.5 or more above a40k0):
  +0.07. Not met.** I expected 65.8 to 66.2. By what was written at 02:46: new text does
  not pay at 100M words counted, a40k3 (reading on to 500M, started 03:59, predicted 14.98
  minutes) will say the same, and the 17-minute mark is not reachable this way. a40k3 runs
  to its end and is reported as it comes out.
- **The cloud's small test pointed the wrong way** (+1.70 for 4.5 times the reading at 10M
  words counted). I had written that its size would not carry over; its direction did not
  either. The reading that fits both: on a weak counter the spotter learns from more text
  what a larger counter would have known anyway; on the 100M-word counter that is already
  in the counts, and the spotter itself is full at about 100M words read (40M 64.8, 100M
  65.0 to 65.2, 120M 65.36 on three sortings, 300M 65.28). Cost of the wrong pointer: the
  stream was built twice as long as needed (6 minutes) and a40k3's 15 minutes.
- The uncounted text is not read slower on the card (1.68 s per million against 1.77 on
  counted text), unlike on the processor.
- The pair after the fix (`a40d100`, sorting `s5` made): 62.18 alone, 64.54 with the
  spotter, 3.09 minutes.

**What is left to lift it: more text counted, which is João's point about scale.** The
counter reads 100M words in about half a minute; the spotter then needs about 3.5 minutes
for 100M words whatever was counted. So 17 minutes hold 600M words counted and more, and
the transformer cannot read that much in 17 minutes (444M words). Never measured above
100M words. **Lines, written before the runs (one counter of 200 kinds, sorting `s5`, the
spotter reads the same first 99M words as a40k0, so only the counted text differs):**

- `a40k1s`: 300M words counted (4 heaps, runs of 3 to 5 words seen once left out).
  **Counting more text pays for this design if it is 0.3 or more above a40k0's 65.21**
  (0.3 is what one spotter moves between two runs).
- `a40k6`: 600M words counted (8 heaps). **Still pays if 0.3 or more above a40k1s.**
- The 17-minute mark is met on one run at 66.2 or more inside 17.03 minutes. Both runs
  should take 5 to 8 minutes.
- Expected, with little to go on: the counter alone +0.5 for 300M and +0.8 for 600M (it
  gained 0.8 from 30M to 100M); with the spotter 65.5 to 65.8 and 65.8 to 66.2. From 10M to
  100M words counted the gain with the spotter was about 0.45 a doubling. If a40k1s is
  under +0.3, counting has flattened too and this design ends near 65.3 on this exam.
- The run a40k1 as first written (300M counted and 300M read) is dropped: the long reading
  is what a40k2 has just shown not to pay. Part B's pair runs (a40d300, a40d100f) follow.

**The shape of the next pod runs, run small in the cloud first (04:09 UTC).** One counter
of 200 kinds, one kept sorting made from the first 2M words, the spotter reading those 2M
words, with 2M, 6M (4 heaps, forgetting) and 9M words (8 heaps, forgetting) counted: all
three run and score, exit 0 (alone 57.11, 57.81, 57.38; with the spotter 58.77, 59.51,
59.57; held-out with the spotter 7.99, 7.67, 7.56 bits). So a40k1s and a40k6 should not
fall over on a slip of mine. Their memory at full size is the one unknown.

João asked at 04:07 where we stand; answered with the table (1 minute ahead, 4 minutes
ahead by 0.70 on three runs a side, 17 minutes behind by 0.9, the reading half of the
scale idea failed, the counting half is next).

**Reading to 500M words: 65.43 at 15.28 minutes. The 17-minute mark is not met (04:16 UTC).**
`a40k3`, one counter of 200 kinds on the first 100M words of the 600M-word stream, the
spotter reading every word of the first 500M once:

| Run | Counted | Spotter reads | Alone | With the spotter | Held-out bits | Race clock |
|---|---|---|---|---|---|---|
| a40d100 (pair 400+200, every 4th word) | 100M | 99M | 62.18 | 64.54 | 8.1503 to 7.7805 | 3.09 min |
| a40k0 | 100M | 99M | 61.74 | 65.21 | 8.3277 to 7.8589 | 3.75 min |
| a40k2 | 100M | 300M | 61.74 | 65.28 | 8.3277 to 7.7568 | 9.26 min |
| a40k3 | 100M | 500M | 61.74 | 65.43 | 8.3277 to 7.7270 | 15.28 min |

- a40k3 over a40k2: +0.15, line 0.3: **not met.** Five times the text read lifts the exam
  by 0.22 in all (65.21 to 65.43), which is inside what one spotter moves between two runs.
- The 17-minute mark (66.2 inside 17.03 minutes): 65.43 at 15.28 minutes, **0.77 short.**
  The transformer's 66.19 there is one run.
- Held-out bits keep falling as it reads (7.859, 7.757, 7.727) and the exam does not
  follow: the same parting of bits and exam as in every test of this night.
- Families that moved most from a40k0 to a40k3: up anaphor_gender_agreement 60.0 to 67.2,
  npi_present_1 47.8 to 53.6, existential_there_subject_raising 59.4 to 63.8; down
  wh_island 65.0 to 58.0, only_npi_scope 50.4 to 44.6, sentential_subject_island 51.6 to 45.8.
- Clock of a40k3: 899 s predicted, 916.6 s measured.

**João ordered everything paused at 04:19 UTC and stopped the pod himself.** State as left:

- The pod: `a40k1s` (300M words counted) had started at 04:16:37 and was cut off about
  three minutes in. Nothing came of it. **The counting half of the scale idea (the lines
  for a40k1s and a40k6 above) is therefore still not measured**, and neither are part B
  (pair on 300M words) and part G (the transformer on 300M and 600M words). The session on
  the pod is ended. Whether the pod's disk (the 600M-word stream `data_pod600`, 4.7 GB,
  348 s to rebuild; the kept sortings `runs/kinds_s5_*`) survives depends on how it was
  stopped. All result files up to a40k3 are in `runs/` here.
- The cloud container: nothing running.
- **A recurrent hidden layer, written tonight, not yet tested against anything**
  (`spot_card.SeqNet`, `learn_seq`, `kinds_seq`, `within_seq`; `SPOT_SEQ=<hidden units>` in
  `pod/spot_race2.py`, off by default). A GRU reads the sentence so far (each word as the
  vector of its kind plus, for the 30,000 most frequent words, its own), in place of the
  bag of row vectors; the rows and the counter's guess stay. No attention. It is a known
  kind of model (class-based recurrent language models on top of counts, about 2011): to
  be said in any report. One smoke run only (2M words counted, 64 units, the processor):
  runs and scores, exit 0, 57.16 alone and 58.51 with it. That says it works, not that it
  helps. The default path (`SPOT_SEQ=0`) was not run again after the edit; the edit only
  adds branches behind `if SEQ`.
- No line was written yet for the recurrent layer. To be written before its first real
  run: the same counter and the same words read as a bag run (cloud: `ck0`, 61.58; pod:
  `a40k0`, 65.21), ahead by 0.5 or more to count, with its seconds on the clock.
