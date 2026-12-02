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
