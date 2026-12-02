"""Held-out bits to name the next word's kind: 5-gram of kinds against the skip model."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, kn, skip as S, fold as F
from numba import njit

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
C0 = 400
kind = np.load(os.path.join(D.DATA, "kinds_%d_%d.npy" % (len(train), C0)))
C = int(kind.max()) + 1
ks, hs = kind[train], kind[held]
is_end = np.zeros(C + 1, dtype=np.bool_)
for w in (".", "?", "!"):
    is_end[kind[words.index(w)]] = True

@njit(cache=True)
def kn_bits(kk, kc, kt, k1, k2, k3, knk, hs, C):
    buf = np.zeros(5, dtype=np.int32)
    tot = 0.0
    for i in range(8, len(hs)):
        m = F.plain_context(hs, i, 0, buf)
        buf[4] = hs[i]
        tot -= np.log2(kn.prob(kk, kc, kt, k1, k2, k3, knk, buf, 4, 4 - m, hs[i], C))
    return tot / (len(hs) - 8)

t0 = time.time()
Kt = F.Tables(25)
F.count_kinds(*Kt.t(), ks, 0, len(ks))
print("5-gram of kinds: %.4f bits per kind (%.0f s)" % (kn_bits(*Kt.t(), hs, C), time.time() - t0), flush=True)
t0 = time.time()
sk = S.Skip(ks, is_end, C)
print("skip tables built in %.0f s" % (time.time() - t0), flush=True)
for use in (1, 2, 3, 4, 6):
    print("skip model, %d items: %.4f bits per kind" % (use, sk.bits(hs, 8, len(hs), use)), flush=True)
for mu in (2.0, 30.0):
    sk.mu = mu
    print("skip model, 6 items, mu %.0f: %.4f" % (mu, sk.bits(hs, 8, len(hs), 6)), flush=True)
