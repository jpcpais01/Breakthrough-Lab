# Rhyme development log (Stage A)

Every version tried, with its numbers, including the ones that failed.
The rules are in `PREREG.md`. At most 12 versions.

## v0 (2026-12-02): the first build, straight from the write-up

Recall by word only (three recent and three best-paid moments of the same
word), continue, inherit, wait, seat. Votes: literal next word and counts
pooled on anchor moments. Backs off to word frequency.

Toy check (a random order-2 chain, 50 words, 20,000 steps; uniform is 5.64
bits, the 5-gram reaches 3.57):

| | bits per word, second half |
|---|---|
| Rhyme v0 | 5.55 |
| Rhyme v0, sameness off | 5.47 |
| 5-gram | 3.57 |

A sentence repeated 50 times still cost 1.25 bits per word at the end.

**Verdict: failed.** The probabilities sum to 1 and frozen scoring leaves
no trace, so the code is honest, but v0 almost never finds the moments
that share its recent context. Recalling six moments of the same word and
extending them cannot find "the last time these three words came in this
order"; a counting model has an index for exactly that. Two more faults:
the vote shares move too slowly at the start, and a rhyme's weight is
shared with the fallback instead of with the other rhymes.

Real text, first 1M words of the Stage A stream, BLiMP dev half (ties wrong):

| | bits per word | BLiMP dev | binding | told once |
|---|---|---|---|---|
| Rhyme v0 | 8.06 | 53.3 | 87.6 | 100 |
| Rhyme v0, sameness off | 8.00 | 50.8 | 0 | 100 |
| 5-gram | 7.42 | 51.9 | 0 | 100 |

So v0 was already level with the 5-gram on grammar and far ahead on
binding, while clearly behind at plain prediction.

## v1 (2026-12-02): recall by context, earned kin, same-kind votes

The pooled memory is now a count of what followed each run of up to four
words (the counts a 5-gram keeps), with the last place each run was seen.
Rhymes are found by that index (the last moment with the longest matching
context), by recency, by continuing, by jumping to a moment where a kin of
the word stood after the same words, and by inheriting. A rhyme whose word
differs votes with the literal next word and with the pooled counts of its
own old context. A new route predicts a word where its kin are expected.

Full Stage A stream (10M words), BLiMP dev half:

| | bits/word at 10k | 100k | 1M | 10M | BLiMP dev | binding | told once |
|---|---|---|---|---|---|---|---|
| Rhyme v1 | 4.46 | 7.69 | 7.16 | 6.82 | 54.5 | 100 | 100 |
| 5-gram | 4.65 | 7.86 | 7.41 | 7.03 | 53.6 | 0 | 100 |

**Verdict: better predictor than the 5-gram at every checkpoint, binding
solved, but only +0.9 on BLiMP. Kill line is +5.** Reading single pairs
shows why: the exam turns on rare words ("documentaries", "legislatures"),
both models price them at 16 to 20 bits, and rare words have no kin yet.

## v2 (2026-12-02): credit flows to kin, shares by context level

A settled bet on (a, b) also counts, in part, for a and the kin of b.
Kin lists of 8. Vote shares kept separately by how many of the last words
the pooled memory knows as a context.

| | bits/word at 1M | 10M | BLiMP dev | binding |
|---|---|---|---|---|
| Rhyme v2 | 7.19 | 6.85 | 54.1 | 100 |

**Verdict: a miss.** No gain on grammar, slightly worse prediction, three
times slower. The kin lists show the fault: every pair scores about 0.3 to
0.4, so the lists are filled by lucky pairs tried once or twice ("dogs":
cereal, juice, closet). The bet is too blunt: almost any noun predicts the
full stop after another noun.

From here on, development uses a home-made singular and plural probe
(`exam.number_probe`, nouns found in the stream itself) and bits per word.
BLiMP dev is looked at once per logged version.

Number probe at 3M words (50% = always prefers the more frequent form):

| | rare nouns (5 to 30 sightings) | mid (30 to 300) | common |
|---|---|---|---|
| 5-gram | 60 | 77 | 92 |
| Rhyme v2 | 60 | 75 | 91 |

## v3 (2026-12-02): stand-ins on trial at every sighting

Every word keeps 16 stand-ins on trial. At each sighting of the word each
of them is tested on both sides: did the words before expect the stand-in
more than its plain frequency does, and is the next word expected more
with the stand-in in the word's place? The ones that keep explaining at
least 1 bit per sighting are the word's kin. New stand-ins come from the
words that followed the same past, and are tested at once on up to 8
earlier sightings that the tape still holds. A word may only stand in for
a word at least as common. Two new votes: what follows the kin of the
last word, and what follows the kin of the word before it. The votes now
take their share from the pooled memory's doubt (what its longest known
context hands down), not from everything.

Tried on the way and dropped, all on the number probe at 3M words: paying
stand-ins by how they compare with each other (cannot tell all good from
all bad), and capping what one sighting can add at 1 bit (kin for 44% of
rare nouns instead of 77%, probe 0.77 instead of 0.80).

Full Stage A stream (10M words), BLiMP dev half:

| | bits/word at 10k | 100k | 1M | 10M | BLiMP dev | binding | told once |
|---|---|---|---|---|---|---|---|
| Rhyme v3 | 4.38 | 7.72 | 7.18 | 6.83 | 55.3 | 100 | 100 |
| Rhyme v1 | 4.46 | 7.69 | 7.16 | 6.82 | 54.5 | 100 | 100 |
| 5-gram | 4.65 | 7.86 | 7.41 | 7.03 | 53.6 | 0 | 100 |

Number probe at 10M words (determiner pairs / verb pairs):

| | rare nouns | mid | common |
|---|---|---|---|
| Rhyme v3 | 63 / 77 | 78 / 87 | 99 / 99 |
| 5-gram | 59 / 62 | 74 / 79 | 99 / 93 |

**Verdict: the first version where kin move grammar, +1.7 BLiMP over the
5-gram, still far from the +5 line.** The gain sits where it should
(subject and verb agreement, determiner and noun, irregular forms) and
comes almost all from the verb side: "what follows the kin of the last
word" works, "a word is expected where its kin are expected" hardly does.
10M words take 370 s, against 12 s for the 5-gram.

## v4 (2026-12-02): a stand-in must earn its seat on both sides

One run at 3M words saved every stand-in's record, and the rules for
keeping kin were compared on it without running again. Asking for 0.25
bits per sighting on each side of the word, instead of 1 bit on the two
sides together, keeps kin for as many rare nouns (79%) and makes them
cleaner: 91% of the kin that are known nouns have the right number,
against 86%. Each side keeps its own standing, used on its own side. The
same-kind vote now takes its share from everything, not only from what
falls through to plain word frequency.

| | bits/word at 10k | 100k | 1M | 10M | BLiMP dev | binding | told once |
|---|---|---|---|---|---|---|---|
| Rhyme v4 | 4.38 | 7.73 | 7.18 | 6.81 | 55.0 | 100 | 100 |
| Rhyme v3 | 4.38 | 7.72 | 7.18 | 6.83 | 55.3 | 100 | 100 |
| 5-gram | 4.65 | 7.86 | 7.41 | 7.03 | 53.6 | 0 | 100 |

Number probe at 10M words (determiner pairs / verb pairs):

| | rare nouns | mid | common |
|---|---|---|---|
| Rhyme v4 | 70 / 77 | 83 / 87 | 99 / 98 |
| Rhyme v3 | 63 / 77 | 78 / 87 | 99 / 99 |
| 5-gram | 59 / 62 | 74 / 79 | 99 / 93 |

**Verdict: better at prediction and on my own probe, no better on BLiMP
(55.0 against 55.3, inside the noise).** Cleaner kin are not what BLiMP
is waiting for. A trace of single words shows the weak point: before a
word, a rare word only borrows from its five or so stand-ins, each of
which is claimed by words with twenty times its own frequency, so
"parameter" after "this" gets about 7% of what its kind as a whole would
give it.

Housekeeping: the corpora and the per-word score arrays had been committed
by mistake (the ignore file had the wrong paths). They are no longer
tracked; `get_data.py` fetches the data.
