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

## Result (run 18:35 to 19:05 UTC, on the A40; numbers in `runs/race_a40/`)

Open half of the exam, ties wrong. Minutes are each side's own clock on the same pod.
Transformer: code dcd60e3. Counting: code 5b8f914.

| | text | minutes | exam | the other side at the same minutes |
|---|---|---|---|---|
| counting, point A | 30M words | 0.30 | 61.32 (again: 61.02, 61.05) | transformer 54.02 |
| counting, point B | 100M words | 0.69 | 62.11 | transformer 58.49 |
| transformer | 100M words | 0.22 | 52.42 | |
| transformer | 100M words | 0.53 | 57.21 | |
| transformer | 100M words | 1.05 | 60.53 | |
| transformer | 100M words | 4.27 | 64.28 | |
| transformer | 100M words | 17.03 | 66.19 | (61.64 at 2 minutes and 64.49 at 8 on the way) |

- **Line 1: ahead at both points**, by 7.30 at point A and 3.62 at point B. Counting wins
  at equal compute on this pod as long as the compute is under a minute.
- **Line 2: between the two marks.** 62.11 at 100M words is "still rising, more slowly":
  +0.8 to +1.1 over the three runs at 30M words, for 3.3 times the text. The least a
  tripling had given before was +1.2.
- **Where they cross.** The transformer reaches counting's best (62.11) after about two
  minutes of training: 1.9 read off its finished runs (60.53 at 1.05 minutes, 64.28 at
  4.27), 2.3 if the 2-minute mark of its 17-minute run (61.64) is used, which is low for a
  run that stops there because its learning rate is still high. That is about three times
  the 0.69 minutes counting took. It goes on to 66.19.
  Counting has no point there: 100M words fill 27 GB of the card's 46 GB, so about 150M
  words is the most this code can count on this card.
- **What I had written beforehand**, all of it at 18:26: point A under half a minute at
  60.5 to 61.5 (0.30 minutes, 61.32); point B under a minute and a half at 62 to 63 (0.69
  minutes, 62.11); transformer under 58 at 0.2 and 0.5 minutes (52.42, 57.21), passing 61
  between 1 and 4 minutes (it does at about 1.4), ending at 64 or more (66.19); line 1
  ahead at both; crossing between 1 and 4 minutes (about 2). Nothing missed this time. The
  expectation of 16:12, before the fast counter, was that line 1 would read "behind": that
  one was wrong: it assumed counting would take three or four minutes, and it takes a third of one.

What the result does not say:
- **One run each**, except point A (three runs within 0.3). A point is noise.
- **Both clocks leave something out.** Counting's stops while a counter is scored. The
  transformer's starts at its first training step: making its tokenizer and cutting the
  text into pieces is left out (the log shows 25 to 55 s of clock per run beyond training
  and exam). Counted in, its short runs would move right and counting's lead under a
  minute would be larger; its long runs would hardly move.
- **This transformer** is small (5.2M weights) and its settings were chosen on a
  processor. A tuned or larger one can only raise its curve at the long end.
- **The price** of the pod was not known when the table was made; `runs/race_a40/RESULTS.md`
  shows the script's default. Every cost is minutes times price, the same price for both.
- The hidden half of the exam was not touched.

**Reading.** Counting with kinds is the cheapest way I know to 61 or 62 on this exam:
18 s and 42 s of one A40, where this transformer needs about a minute and a half and two minutes. Its
score grows by about one point for 3.3 times the text. The transformer's grew by 3.8
points from 1 to 4 minutes and by 1.9 from 4 to 17. Counting's curve stops at 0.69
minutes because the card is full, not because it has stopped rising: with 3.3 times the
text in 2.3 times the minutes, as from A to B, the next point would sit near 63 at 1.6
minutes, where the transformer has about 61. That is a guess from two points, and line 2
says the slope is already flattening. On this card as the code is, the transformer wins
at any budget above about two minutes.

## The pair (written 19:13 UTC, before it runs): do the counter and the transformer know different things?

The race compared the two alone. The transformers of the race are saved on the pod, and
the counter takes under a minute to make again. So one more question costs ten minutes:
score every exam sentence by the **sum of the two models' log-probabilities**, with no
weights and nothing fitted, and see if the pair beats the transformer alone at the same
total minutes (the transformer's minutes plus the counter's; the transformer alone at
that total is read off its finished runs as in line 1, and past its longest run the slope
of its last two runs is carried on, which is fair to it).

`pod/pair.py` makes the counters again (30M and 100M words; their scores will differ a
little from points A and B, since the first guess is not repeatable), loads each of the
five transformers, checks that it reproduces its race score, and prints the table. It also
shows the pair with the counter's score counted half and twice, to see how much the plain
sum leaves on the table; those two columns are not part of the line.

**The line**, on the pair with the 100M-word counter at the transformer's two longest runs
(4.3 and 17 minutes), where the transformer alone has 64.3 and 66.2:
- **Ahead by 1.0 or more at both**: counting knows something this transformer has not
  learned in 17 minutes, and adds it for 42 seconds. Then the counter is worth having
  beside a transformer at every budget, and the next step is to let the transformer
  train on top of it.
- **Ahead by less than 0.3 at both** (or behind): what counting knows is a part of what
  the transformer learns. Its win is the first minute and nothing more.
- **Between**: said as it is.

What I expect: the pair is ahead by 2 to 4 points beside the 1-minute transformer, by 0.5
to 1.5 beside the 4-minute one and by 0.2 to 1.0 beside the 17-minute one. So "between".

## The pair: result (run 19:20 UTC; table in `runs/race_a40/PAIR.md`)

**The line reads "counting adds nothing to a trained transformer": -0.10 and -0.40.**

| transformer, minutes | alone | pair with the 100M-word counter | total minutes | transformer alone at the total | pair ahead by |
|---|---|---|---|---|---|
| 0.22 | 52.42 | 58.42 | 0.90 | 59.77 | -1.35 |
| 0.53 | 57.21 | 60.44 | 1.21 | 60.91 | -0.47 |
| 1.05 | 60.53 | 62.02 | 1.72 | 61.86 | +0.16 |
| 4.27 | 64.28 | 64.39 | 4.94 | 64.48 | -0.10 |
| 17.03 | 66.19 | 65.84 | 17.71 | 66.24 | -0.40 |

- The five saved transformers reproduced their race scores to four places, so the pair
  was built from the models of the race.
- **What I expected was wrong at every budget.** I had written +2 to +4 beside the 1-minute
  transformer, +0.5 to +1.5 beside the 4-minute one, +0.2 to +1.0 beside the 17-minute
  one. It is +0.16, -0.10 and -0.40.
- **At the long end the counter lowers the score before its minutes are even charged**:
  65.84 for the pair against 66.19 for the 17-minute transformer by itself. Counting the
  counter's score half as much gives 66.32, which is +0.13 and inside the noise; counting
  it twice gives 64.84.
- Beside a weak transformer the pair is, as it should be, better than the transformer
  (58.42 against 52.42), but worse than the counter by itself (62.53). A weak partner
  drags a better one down in a plain sum.

**Reading (first written 19:22; the second and third sentences are too strong, see "The
pair, paradigm by paradigm" below).** What the counter knows about this exam, the
transformer has learned by itself within its first minute or two. The counter is not a
second kind of knowledge that a trained network lacks. It is the same knowledge, reached
faster and then left behind.

**The counters ran once more for this test, and they moved.** 30M words: 60.94 (the
race: 61.32, 61.02, 61.05; four runs, mean 61.08). 100M words: 62.53 (the race: 62.11; two
runs, 0.42 apart, mean 62.32). On the means the gain from 30M to 100M words is +1.2, the
same as the earlier tripling. Line 2 was judged on the race's one run, as the rules say,
and stays "still rising, more slowly"; a mark set 0.4 above and 0.4 below one run cannot be
read from one run when two runs differ by 0.42. That is a fault of the line I wrote, and
the honest reading is: about +1.2 for 3.3 times the text, with 0.3 either way.

## The pair, paradigm by paradigm (added 19:28 UTC, after the result; table in `runs/race_a40/per_paradigm.csv`)

The overall score hides a large difference. Counter = mean of its two 100M-word runs,
transformer = the 17-minute one, 67 paradigms, test half.

| | paradigms | examples (counter against transformer) |
|---|---|---|
| counter ahead by 3 points or more | 19 | left_branch_island_echo_question 82.9 against 44.2, sentential_subject_island 49.1 against 30.8, adjunct_island 68.1 against 54.2, determiner_noun_agreement_irregular_1 88.5 against 76.2, intransitive 60.5 against 50.4 |
| within 3 points | 14 | |
| counter behind by 3 points or more | 34 | only_npi_licensor_present 47.0 against 96.6, anaphor_number_agreement 47.5 against 94.2, ellipsis_n_bar_2 50.8 against 79.8, anaphor_gender_agreement 41.3 against 69.2, principle_A_c_command 52.0 against 73.0 |

- **The two do not know the same things.** Taking the better of the two on each paradigm
  gives 69.06 against the transformer's 66.19. That is not a model: it chooses with the
  answers in hand, and choosing the larger of two noisy numbers flatters it a little
  (about 500 sentences a paradigm, so two points of noise each).
- **The plain sum cannot use the difference.** Where the pair test's counter is ahead (18
  paradigms, by 10.1 on average) the pair keeps 7.0 of it. Where it is behind (32
  paradigms, by 13.1 on average) the pair gives up 4.9. Over all 67 that is +2.29 gained
  and -2.64 lost, net -0.35, which is the 65.84 against 66.19 above. The pair is above
  both of its parts on 16 paradigms and below both on 4.
- **So the corrected reading is:** the counter is ahead where a short stretch of words
  decides (islands, irregular nouns, what a verb takes) and far behind where one word must
  answer to another some distance away (a licensor, an antecedent, a missing noun). The
  transformer has not "learned what the counter knows": at 17 minutes it is still at
  44 on a paradigm the counter has at 83. But a sum cannot tell which of the two to
  believe on a given sentence, and the counter is wrong with confidence on the far ones.
- **What would be needed to use it:** something that says, sentence by sentence, which of
  the two to believe, without seeing the exam. The most it could be worth here is the 2.9
  points of the answers-in-hand figure, and the transformer by itself gains 1.9 by running
  from 4 to 17 minutes. I did not build this, and I would not expect it to change the
  picture.
- One paradigm carries most of the 0.42 between the counter's two 100M-word runs:
  only_npi_licensor_present, 35.0 in one and 59.0 in the other. The middle paradigm moves
  1.4 points between the two runs.


## Correction, 20:06 UTC, after João's question: what more text could do

João asked: counting was ahead at the same compute, so what is the problem, and does it
really not scale with more words? Rechecked, and two things I wrote were too dark.

1. "The transformer wins at any budget above about two minutes" holds only with the card
   as the limit. Counting has no point after 0.69 minutes because 100M words fill the
   card. The transformer passes the point where counting had to stop.
2. At 19:33 I told him that with more text the **best case** was "level with the small
   transformer to four minutes". That was a cautious case. It let counting's minutes grow
   in step with its text. Measured, 3.33 times the text took 2.34 times the minutes
   (exponent 0.71: sorting into kinds works on distinct pairs of words, 0.67; counting
   with kinds is nearer to in step, 0.90).

What the two measured sizes give when carried on (means of the runs: 61.08 at 30M words,
62.32 at 100M; +1.24 for 3.33 times the text, +1.13 a tripling). Nothing below 100M is
measured; all of it is a guess from two points:

| words | gain holds, minutes as measured | gain holds, minutes in step with text | gain shrinks by a fifth each tripling, minutes as measured | card memory as the code is |
|---|---|---|---|---|
| 250M | 63.3 at 1.3 min, transformer 61.2 | 63.3 at 1.7 min, transformer 61.9 | 63.1 at 1.3 min, transformer 61.2 | about 63 GB |
| 1B | 64.7 at 3.6 min, transformer 63.8 | 64.7 at 6.9 min, transformer 64.9 | 64.0 at 3.6 min, transformer 63.8 | about 230 GB |
| 3.3B | 65.9 at 8.7 min, transformer 65.3 | 65.9 at 23 min, transformer 66.6 | 64.6 at 8.7 min, transformer 65.3 | about 700 GB |
| 10B | 67.1 at 20 min, transformer 66.4 | 67.1 at 69 min, transformer 68.1 | 65.1 at 20 min, transformer 66.4 | about 2,000 GB |

So: if the gain per tripling holds and the minutes keep growing as measured, counting
stays ahead of this transformer through 17 minutes. If the gain keeps shrinking as it has
(2.8, 1.8, 1.3, 1.1 a tripling), or the minutes grow in step, the transformer passes it
at about 4 or 5 minutes. I have not measured which. The memory column is why: 1B words do
not fit any card as the code is.

What still argues against: the families that need a far word are under a coin flip at
both sizes (anaphor number 42.8 and 47.5, the "only" family 48.8 and 47.0; 23 of 67
families under 50 at 30M words and 23 at 100M), although the families under 50 at 30M
gained 2.3 points on average and the others 0.3. And this transformer is small and its
settings were chosen on a processor.

Lesson: this is the third time today that I closed the counting line on an axis I had not
measured, and each time the cautious reading was written down as the limit. A carried-on
curve is given with its best and its worst case, named as such.
