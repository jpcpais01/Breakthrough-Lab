"""The exam scored in one go (fast.exam_text, fast.score_all) against the exam scored a sentence
at a time (fold.blimp), and the same for the held-out text. They must agree to the last bit.

    python tests/fast_exam.py WORDS KINDS
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import data as D, fold as F, fast as FA

n, C = int(sys.argv[1]), int(sys.argv[2])
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts, n)
m = F.Fold(train, words, C=C, rules=None, log=lambda *a: None)
t0 = time.time()
names, sizes, toks, spans = FA.exam_text("dev")
lp = FA.score_all(m, m.ids(toks), spans)
new = FA.exam_score(lp, spans, names, sizes)
t1 = time.time()
old = F.blimp(m, "dev")
t2 = time.time()
print("exam in one go %.1f s, a sentence at a time %.1f s" % (t1 - t0, t2 - t1))
print("exam: %s (%.4f and %.4f)" % ("the same in every paradigm" if all(old[k] == new[k] for k in old) else "DIFFERENT", old["MEAN"], new["MEAN"]))
a = F.held_bits(m, held)
b = float(-FA.score_all(m, held, FA.held_spans(len(held)))[1:].mean())
print("held-out text: %.6f and %.6f bits per word, %s" % (a, b, "the same" if abs(a - b) < 1e-12 else "DIFFERENT"))
