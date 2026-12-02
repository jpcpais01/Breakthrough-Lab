# The race on one pod: counting against the transformer, same machine, same cost

Written 2026-12-02, 16:12 UTC, before any run on the pod.

## Why

On a machine with no graphics card, three counters on 30M words score 61.25 on the open half
of the exam in 9 core-minutes, a score the small transformer passes after about 314
(`DEVLOG.md`, "The three ways, in one place"). João's rule is to judge at equal compute. A
core-minute is where a transformer is at its slowest, and counting as written does not use a
graphics card. So the fair unit is total cost: the same pod for the same time costs the same
money, whichever part of it is working.

## What runs

Amended 16:21 UTC, still before any run: João settled the unit ("obviously the fair unit is
total cost") and chose the pod, and the transformer's minutes became runs of their own.

Everything on one pod, started by one line (`bash fold/pod/go.sh`). João's pick: two slices
of an RTX PRO 6000 with 24 GB each, 16 processor cores, 62 GB of memory, $1.38 an hour. The
transformer uses one card. The second is idle; the pod was picked for its memory.

- **Cost**: the price of the pod times the minutes a side needs. Both sides pay the same
  price, so the minutes carry the comparison.
- **Transformer**: the contestant of the Fold test (`gpt.py`: 4 layers, width 256, 8000 word
  pieces, 5.2M weights), trained on the card with mixed precision, 128 windows of 128
  pieces per step, the same rate and schedule as before. One run for each budget of 1, 4 and
  16 minutes, so that each score is what that many minutes can buy (a long run read off
  half-way has not yet cooled its rate). A run of 32 minutes is added only if counting ends
  ahead of the 16-minute score and took longer than 16 minutes. It reads the largest text
  the pod holds for the counters (the same words). Time spent on the exam does not count.
- **Counting**: kinds only, as frozen for the Fold exam, three counters (400, 200, 300 kinds)
  mixed word by word, each on its own processor core, side by side when the memory holds
  three and one after another when it does not.
  - Point A: 30M words of the stream of this afternoon (`FOLD_STREAM=big`). The same text
    and code as the 61.25, so the score is known and only the minutes are new.
  - Point B: 100M words (`FOLD_STREAM=pod`): the same first 44.6M, then English Wikipedia
    (dump 20231101, from its second file on, so that the sample already read is not read
    twice). If the pod's memory does not hold 100M (about 42 GB for one counter), 60M, and
    I say so. Point B counts on the cores while the transformer trains on the card.
- **Minutes**: time by the clock on the pod. For a counter, from the start of sorting the
  words into kinds to its last count; side by side a point costs its slowest counter, one
  after another the sum. A point's minutes are the minutes as run on this pod, and the
  other figure is reported beside it. For the transformer, minutes of training. Fetching the
  text and cutting it into words is shared by both sides and reported apart, and so is the
  first compiling of the code on either side. Processor core-minutes are reported too.

## Amended 2026-12-02, 17:59 UTC, before any run on a pod: the counter is the fast one

João, 17:03: no race with the processor counter. First the fastest counter that can be
built (card, cores or both), then both sides run. Nothing above has run on a pod. What
changes, and what does not:

- **Counting** is `fast.py` (`DEVLOG.md`, "The fast counter"). The model is the same: kinds
  only, three counters (400, 200, 300 kinds) mixed word by word. The counts are made by
  sorting on the card and are identical to the old ones for the same kinds (checked to the
  last bit at 1M and 9.8M words). The sorting into kinds is the same rule with a different
  first guess and a search that tries the likeliest kinds on all cores. It reaches the same
  measure on average, but not the same kinds, so **point A is not a copy of the 61.25**: on
  this machine without a card the fast counter scored 60.8 at 30M words (single counters
  moved by -0.9 to +0.4). Whether that half point is noise is measured, not assumed: point A
  runs again with two other first guesses.
- **One after the other.** The fast counter uses the card and every core, so the two sides
  no longer run side by side. Each has the whole pod while it runs.
- **Minutes of counting**: the clock of `fast.run`, from putting the text on the card to the
  last count. It stops while a counter is scored (each is scored as soon as it is made and
  then dropped, so the memory holds one counter at a time), as the transformer's clock
  stops during its exams. Compiling is done by a warm-up run before, as before.
- **The pod** is the one João rented at 17:17: one A40, with the cores and memory it has
  (read on the pod). The price goes into the table through `RACE_PRICE`.
- **Lines 1 and 2 stand as written.** Point B stays 100M words (60M if the memory is short).

What I expect now, written so that it can be wrong: point A in under a minute at 60.5 to
61.5; point B in under three minutes at 62 to 63. The transformer needs more than three
minutes on this card to pass 61, so line 1 reads "ahead" at both points. Its 16-minute run
on 100M words ends above counting's best (64 or more). If so, counting wins the cheap end
and the transformer the expensive end, and the open question is where they cross.

## Amended 2026-12-02, 18:26 UTC, after the first timings on the pod, before any race run

What has run on the pod so far: the checks of the counter against fold.py (9.8M and 30M
words, the same), two timing runs of the whole counter on 30M words (24 s and 22 s by its
clock; exam 60.95 and 61.31 with the same seed, because the first guess is not repeatable
on a card), a breakdown of the seconds, twelve timing steps of the transformer (0.026 s per
step of 16,384 pieces) and the building of the 100M-word text. No race run.

- **The pod**: one A40 (46 GB), 7.65 processor cores, 50 GB of memory.
- **Two short transformer runs are added: 0.2 and 0.5 minutes**, beside the 1, 4 and 16.
  Point A will take about a third of a minute. Line 1 as written reads the transformer as
  a coin flip before its shortest run, and at a third of a minute that flatters counting.
  Now its score there is measured.
- **The transformer runs first.** Its runs do not depend on the counter. While they run
  the counter may still get faster, by changes that leave the kinds and the counts the same
  (checked against the code before the change). Counting's points run after, with the code
  as it then is, and the results name the commit.
- **The two timing runs are not race points.** They are reported beside point A, as two
  more samples of the same thing.

What I expect, updated (the earlier lines stay as written): point A in under half a minute
at 60.5 to 61.5; point B in under a minute and a half at 62 to 63. The transformer is under
58 at 0.2 and 0.5 minutes, passes 61 between 1 and 4 minutes, and ends its 16 minutes at 64
or more. So line 1 reads "ahead" at both points, and the crossing is between 1 and 4 minutes.

## 18:35 UTC: the transformer's first runs are void (a fault in its set-up, found on the pod)

The transformer's runs started at 18:26. Its log showed 12,183 pieces for a limit of 8,000
and 430M pieces for the 100M words (4.3 per word; on the 10M text it is 1.2). All of
Wikipedia has thousands of rare characters. Each took a place in the vocabulary, none was
left for pieces of words, and the transformer read letter by letter with 128 letters in
view. Its three finished runs scored 48.39, 52.11 and 52.63 (0.2, 0.5 and 1 minute). They
are void: a transformer crippled by my tokenizer is not the opponent this race is about.

The fix (`gpt.py`, commit 00007a8): the 256 commonest characters keep pieces of their own,
the others become `<unk>`. On the pod: 129.8M pieces for the 100M words, vocabulary 8,000.
The runs were stopped at 18:35 (the 4-minute run was at 3.6 minutes, not scored) and started
again from the first. The void logs are kept on the pod under `runs/race/void_letters`.
Nothing else changed: same model, same settings, same budgets. Counting had not run.

The tokenizers of the 10M text (2,116 single characters, about 5,900 pieces of words) and of
the 44.6M text were made before the fix. The overnight transformer numbers (10M text) are
not touched by it and stand as they were.

## Lines

Score: open half of the exam, ties wrong, one run each. The hidden half stays untouched.

1. **Counting holds on the pod.** At the minutes of each counting point, read the
   transformer's score at the same minutes off its runs (straight lines between them on a
   log scale of time; before its shortest run, a coin flip; after its longest, that run's
   score, which flatters counting and is flagged).
   - Ahead at both points: counting wins at equal compute even with the transformer on the
     card and counting beside it on the cores. Next: more text, and counting on the card.
   - Behind at both: on this pod the transformer wins at equal compute against counting as
     written. The idea then stands or falls with counting on the card, which is the next
     test and not a rescue of this one.
   - Ahead at one: said as it is, with both numbers.
2. **The slope holds.** Point B at 62.5 or more (61.25 plus 1.2, the least a tripling has
   given): text still pays. Under 61.75: it has levelled off. Between: still rising, more
   slowly.

## What I expect, written so that it can be wrong

The transformer reaches its 63.8 within a few minutes on the card, and is at or above
counting's 61.25 by the time counting's 30M point is done (about 3 to 4 minutes side by
side). So I expect line 1 to read "behind", or ahead only at point A by a small margin.
Line 2: 62 to 63 at 100M words. (Written at 16:12, before the amendment, and left as it was.)

## What this race does not decide

- Counting on a graphics card. Sorting and adding are what a card does fastest, and none of
  my code uses it.
- A larger transformer or a tuned one. This one is small and its settings were chosen for a
  processor. A better opponent can only raise the transformer's curve.
- More than one run. A point is noise.
