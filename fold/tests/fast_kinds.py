"""Sorting words into kinds, the frozen way against sweeps that try few kinds per word.

    python tests/fast_kinds.py WORDS KINDS FEW [SWEEPS [THREADS]]     (FEW = 0: the frozen way)
Judged by the sorting's own measure (bits of company per word) and the time. No exam.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import data as D, kinds as K

n, C, few = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
sweeps = int(sys.argv[4]) if len(sys.argv) > 4 else 8
threads = int(sys.argv[5]) if len(sys.argv) > 5 else 0
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts, n)
t0 = time.time()
kind, end, info = K.learn(train, words, C=C, few=few, sweeps=sweeps, threads=threads, late=int(os.environ.get('KINDS_LATE', '0')))
print("few=%d sweeps=%d threads=%d: %.4f bits of company after the last sweep, %.0f s in all" % (few, len(info["sweeps"]), threads, info["sweeps"][-1]["bits"], time.time() - t0))
np.save(os.path.join(D.DATA, "kinds_test_%d_%d_few%d_s%d_t%d.npy" % (len(train), C, few, sweeps, threads)), kind)
