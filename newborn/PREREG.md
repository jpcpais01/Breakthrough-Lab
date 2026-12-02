# Newborn race, first look: fixed before the run

Written 2026-12-02, before any model was trained. One seed, one unseen language.
**This run cannot count as the result.** It is only a reason to continue to the full
fair race or to stop.

## The question

Take two identical networks. The **Knower** is trained the normal way on many
languages. The **Newborn** is trained on the same text, but the 256 byte values are
shuffled afresh at every training step, so its weights cannot hold any language, only
the ability to learn one. Both then meet a language neither has seen. The Newborn reads
it once, with no gradient step, into a permanent memory. Its opponents learn the
same bytes by gradient descent or by counting.

Who predicts held-out text better after N bytes, for N from 1k to 1M?

## What is already known (checked 2026-12-01 and 2026-12-02)

- "Learning to Learn a Language" (PFLM, arXiv 2610.05879, Oct 2026) already shows a
  model that never saw language learning six real languages by reading alone, out to
  1M bytes. It has no gradient opponent, no crossover and no n-gram or PPMd baseline
  on text, and it learns from synthetic data, not shuffled real text.
- Lexinvariant language models (arXiv 2305.16349) shuffle symbols per sequence, to
  512 tokens of context, English only, with no fine-tuning or n-gram opponent.

So reading-only learning of an unseen language is **not** new. What this race adds is
the head-to-head against tuned gradient learning with a crossover point, strong
counting baselines, and shuffled real text as the source of the learner.

## Protocol

- **Unit:** raw UTF-8 bytes of Wikipedia (dump 20231101), no cleaning. Same unit and
  source as PFLM, so the curves can be compared.
- **Unseen language:** Finnish. The whole Uralic family is kept out of training.
  Chinese, Japanese and Korean (three of PFLM's test languages) are kept out too and
  serve as extra reference streams.
- **Training text:** up to 16 MB from each of about 100 other Wikipedias (list in `data.py`).
- **Network (both racers):** 8 layers, width 448, about 20M parameters. Ordinary layers
  see a 1,024-byte window. Two memory layers also look things up in everything read
  earlier in the life. The memory is the text itself: each position has a key made by a
  small network from the 16 bytes before it, and its value is the byte found there. A
  memory layer asks for contexts like the current one, gets the 64 best matches from an
  exact search over the whole past, and reads back which bytes followed. The final
  prediction is a learned mixture of the network's own guess and of what each memory
  head found.
  The Knower has 256 extra, never-trained input symbols; nothing else differs.
- **Training:** same lives, same number of steps, same optimiser for both. A life is 49k
  to 131k bytes of one language, read window by window. Budget 2.5 hours per model on
  one RTX 5090.
- **Finnish text:** S = one stream of 2^20 bytes. Validation V = 48 windows and test
  T = 100 windows of 1,024 bytes, taken from later articles than S.
- **Score:** bits per byte on T, bytes 2 to 1,024 of each window, each predicted from
  the bytes before it in the window. Every method has learned from exactly S[:N], for
  N = 1k, 3k, 10k, 30k, 100k, 300k, 1M.

## The arms

| Arm | How it learns S[:N] | Tuned on V |
|---|---|---|
| **Newborn** | reads it once into memory, no gradient, Finnish bytes shuffled | k (64 or 256) |
| **Kneser-Ney** | interpolated modified Kneser-Ney byte n-grams | order 1 to 10 |
| **PPMd** | the PPMd compressor (variant I) | order 3 to 16 |
| **Fine-tuning, new symbols** | Knower, Finnish in 256 never-trained symbols; 8 runs per N: embeddings only (3 rates), all weights (3 rates), embeddings then all weights (2 rates) | run and stopping step |
| **Fine-tuning, normal bytes** | Knower, Finnish in its real bytes; 4 learning rates | run and stopping step |
| **Fine-tuning + memory** | the best normal-bytes run, which then also reads S[:N] into memory | k |
| **Knower reads once** | Knower reads Finnish in real bytes into memory, no gradient | k |
| **PFLM** | the published 300M model reads S[:N], frozen | nothing |

Fine-tuning picks its stopping step and its settings on V after seeing all of S[:N].
That is generous to fine-tuning on purpose.

## Lines, unchanged from the memo

- **Kill 1:** the Newborn does not beat Kneser-Ney at N = 100k. If this falls, the run
  stops there and the Knower is not trained.
- **Kill 2:** fine-tuning in new symbols is ahead of the Newborn at any N below 30k.
- **Win:** the Newborn is ahead of Kneser-Ney, PPMd and fine-tuning in new symbols at
  every N up to 1M.
- **In between** (a crossover between 30k and 1M): one check with 4x more lives.

The binding fine-tuning arm is the one in new symbols, because the kill test was
defined as both racers meeting an unseen language in unseen symbols. The three arms
that use Finnish's real bytes give the Knower everything it knows about the Latin
script, digits, names and loan words. They are the sceptic's arms. They are reported
next to the lines, and a loss to them will be stated as a loss, but they do not move
the kill lines.

## Left out of this first look

- More seeds and a second unseen language.
- An active-forgetting Knower and an unlimited-epoch learner trained from scratch.
- A copy of our network trained on PFLM's synthetic data instead of shuffled text.
- PFLM is scored on fewer test windows at large N, because each window costs it a full
  pass. The number of windows is reported, with the Newborn's score on the same windows.

## Known weak points

- One training run per model. A bad run of either model changes the picture.
- The Newborn has seen at most 131k bytes per life in training and is tested to 1M.
- Memory keys see only the 16 bytes before a position. Matching on longer or more
  abstract context is left to the deep layers, which is a real limit of this first version.
- The design of the memory changed once during small tests in the cloud, before any real
  run: the first version stored network activations, and a toy test showed the Newborn
  learning each life with its weights instead of its memory. The version above makes
  that impossible, because symbols are reshuffled at every step. The mixture read-out
  was added after the same toy tests showed that the network could not turn counts of
  what it found into calibrated probabilities.
- Kneser-Ney is my own implementation. Its probabilities are checked to sum to one;
  it has not been compared against SRILM or KenLM.
