# Slots kill test: rules fixed before any run

Written 2026-12-03 02:20 UTC, before any model was trained. Idea and lines: Claude Doc
"Slots: learn a fact at its first sighting" (https://claude.ai/artifact/JhgbGLbf9CZ59AFNw1Zr24).
João said go at 02:15 UTC. Anything changed after a run starts is logged in `DEVLOG.md` with its time.

## Question
How many sightings does a fact need in each design, at equal compute and equal text?

## World (`world.py`, seed 0)
- Invented people, each with a unique two-token name (first name of 400, last name of 1,000) and
  5 attributes, each one token: birth city (200), birth year (100), employer (300), university (150), major (100).
- A sighting = one biography: 5 sentences, one per attribute, in random order, each sentence in one of
  6 patterns per attribute, full name in every sentence.
- Sightings per person come in bins: 1, 2, 4, 8, 16, 32, 64, 128, 320
  (people per bin: 1000, 1000, 1000, 1000, 500, 250, 125, 64, 48). One pass over all sightings, shuffled.
  Departure from the doc: Zipf replaced by fixed bins so every bin has enough people to measure; same range.
- Half of each bin are "QA people": their training text also holds one question-answer line per attribute
  in each of 2 training question patterns. The other half are "exam people": no questions about them in training.
- Exam: one question per exam person per attribute in each of 2 question patterns never used in training.
  Exam people are split 20% dev / 80% test (by a hash of the name). Learning rates are chosen on dev; lines are read on test.
- An answer is right when the argmax over the whole vocabulary is the attribute token.

## Contestants (same text, same order, one pass)
Core: decoder transformer, 4 layers, width 256, 4 heads, feed-forward 1024, context 128, batch 16 sequences of 128 tokens.
- **A** plain transformer. Adam, learning rate tuned over {1e-3, 3e-3, 1e-2} (cosine to 10%, warm-up 2%).
- **B** A with the feed-forward of layer 3 replaced by a product-key memory: 512 x 512 = 262,144 slots,
  value width 256, best 8 read, query layer-normed, keys learned with the core. Slot values by Adam (sparse);
  value learning rate tuned over {1, 10, 30} x the core rate (core rate fixed at A's best). The published design.
- **C** B with one change: each slot value moves by plain gradient times beta / c, where c = sum of squared read
  weights the slot has ever received (a soft count), c floored at 1 and capped at 64 (the floor 1/64). beta tuned over 3 values
  set from a 2-minute smoke test of stability before the real runs (logged). Core and keys exactly as B.
- **D** a word-count model on the same text (interpolated counts, 4 words back). Reference only.
Compute: B and C read 8 slots instead of a 256x1024x2 feed-forward; their per-token multiply-adds are reported.
They are not above A's, so A is not disadvantaged.

## Measures
Test accuracy against sightings per person (per bin). k50 = sightings where accuracy first reaches 50%
(linear in log2 sightings between bins). If an arm never reaches 50%, k50 is reported as "> 320" and ratios as lower bounds.

## Lines (read on the mean of 3 seeds at each arm's dev-chosen setting)
- **Win (all three):** k50(C) at least 10x smaller than k50(B); C at least 80% on people seen 4 times or fewer
  (bins 1, 2, 4 pooled) while A and B are under 30% there; C within 5 points of B at 320 sightings.
- **Kill (any one):** k50(C) less than 3x smaller than k50(B); or C more than 10 points below B at 320 sightings.
- **In between:** one rerun with 4x the people before any verdict.
- **Theory check (reported, not a line):** k50(A) at its three learning rates. If it does not fall as the step grows,
  the "step size sets k" diagnosis is wrong, whatever C does.
