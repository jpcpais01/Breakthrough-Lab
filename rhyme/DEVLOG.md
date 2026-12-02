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

## v5 (2026-12-02): kinds

Every word follows its best stand-in (one that earned 0.5 bits per
sighting on each side and is more common than the word), and that word
its own, up to a root. The root names the word's kind. The pooled memory
keeps two more counts: which kind followed each run of words, and which
word followed each run of kinds. Two new votes use them: the kind these
words expect, times the word's share of its kind; and what followed the
kinds of the last words. The kinds are drawn again at widening intervals
(each 1.25 times later than the last), and each time the tape is gone
over again so the two counts match the kinds as they now stand. A first
build without that second look gave nothing: the kinds kept changing
their root and their counts were scattered.

The kinds are real. The largest at 10M words, by their most common words:
made found led gave published (921 words); book car ball box chair (659);
europe england germany france india (614); 2010 2011 2008 (501); 1 2 3 5 4
(412); roman british french english (381); john thomas joseph david (317);
the your his their its (262); get make take tell give (255). Where a rare
word sits in a clean kind the vote is strong: at 3M words "protons" after
"these" gets 23 times the pooled memory's probability, after "this" 0.8
times.

| | bits/word at 10k | 100k | 1M | 10M | BLiMP dev | binding | told once |
|---|---|---|---|---|---|---|---|
| Rhyme v5 | 4.38 | 7.73 | 7.17 | 6.79 | 55.4 | 100 | 100 |
| Rhyme v4 | 4.38 | 7.73 | 7.18 | 6.81 | 55.0 | 100 | 100 |
| Rhyme v3 | 4.38 | 7.72 | 7.18 | 6.83 | 55.3 | 100 | 100 |
| 5-gram | 4.65 | 7.86 | 7.41 | 7.03 | 53.6 | 0 | 100 |

Number probe at 10M words (determiner pairs / verb pairs): rare nouns
70 / 79, mid 82 / 89, common 99 / 98.

**Verdict: the best version on every measure, and BLiMP has not moved.**
Three versions in a row made the kin cleaner, the prediction better and my
own probe better, and BLiMP dev stayed between 55.0 and 55.4. The design
is frozen here.

## Stage A result (2026-12-02), on the BLiMP test half

Frozen v5, the full Stage A stream (10M words), numbers from the test half
(pairs 500 to 999), which no version had seen.

| | bits/word at 10k | 100k | 1M | 10M | BLiMP test | binding | told once | seconds |
|---|---|---|---|---|---|---|---|---|
| Rhyme | 4.38 | 7.73 | 7.17 | 6.79 | 55.2 | 100 | 100 | 459 |
| Rhyme, sameness off | 4.40 | 7.77 | 7.26 | 6.90 | 53.7 | 25 | 100 | 68 |
| 5-gram | 4.65 | 7.86 | 7.41 | 7.03 | 53.5 | 0 | 100 | 12 |

Against the lines of `PREREG.md`:

- Rhyme is 1.7 BLiMP points above the 5-gram. The kill line is "less than
  5". **Met.** The gain is real (up in 44 of 67 paradigms, down in 23,
  1.7 +- 0.5 over paradigms) and small.
- Sameness off costs 1.5 BLiMP points. The kill line is "less than 2".
  **Met.**

So Stage A meets both kill lines after 6 of the 12 versions allowed. By
the rules, this is reported and no pod is rented. The transformer
contestants were not run.

What held up:

- Prediction. 3.5% fewer bits per word than the 5-gram at 10M words, and
  ahead at every checkpoint from 10k words on. About half of that comes
  from recall without sameness, half from sameness.
- Binding in context. 100% against 0% for the 5-gram and 25% with sameness
  off, on made-up names never seen before.
- Kinds of words grow from earned stand-ins alone, online, with no
  clustering step.

What did not: grammar it was never shown. A word's kind, earned from 5 to
30 sightings, follows meaning more than grammar (the best stand-in of
"systems" is "system", of "schools" is "school"), the votes that use kinds get small shares because
they help on few words, and most of BLiMP at this size turns on things
that kinds of single words do not carry (what a verb needs after it, a
gap far back in the sentence, which name a pronoun can point to).
