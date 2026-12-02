"""Settings of the far words' vote, compared on watched text and held-out bits only (no exam).

    python tests/far_grid.py "alpha,sure,pair,share[,agree]" ...
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, far as FA

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
A, ks, base, half = FA.prepare(train, words)
for arg in sys.argv[1:]:
    v = [float(x) for x in arg.split(",")]
    alpha, sure, pair, share = v[:4]
    agree = len(v) > 4 and v[4] > 0
    print("alpha %g sure %g pair %d share %g agree %d" % (alpha, sure, pair, share, agree), flush=True)
    L, G, info = FA.fit(A, ks, base, half, alpha=alpha, sure=sure, pair=bool(pair), share=share, agree=agree, held=held)
    np.savez_compressed(os.path.join(D.DATA, "far_grid_%s.npz" % arg.replace(",", "_")), L=L, G=G)
