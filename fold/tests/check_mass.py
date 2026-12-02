"""Check: what the exact-word counter gives a kind equals the sum over that kind's words,
and the probabilities of all words sum to 1."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, kn

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts, 200_000)
m = F.Fold(train, words, C=60, log=lambda *a: None)
rng = np.random.RandomState(0)
seen = np.nonzero(m.counts > 0)[0]
worst = 0.0
for trial in range(6):
    p = int(rng.randint(10, len(held) - 10))
    ctx = held[p - 6:p].astype(np.int32)
    k = int(rng.randint(0, m.C))
    mem = np.nonzero(m.kind[:m.V] == k)[0]
    tot = 0.0
    for w in mem:
        seq = np.concatenate([ctx, [w]]).astype(np.int32)
        tot += kn.prob(*m.W.t(), seq, len(seq) - 1, 0, w, m.V)
    seq = np.concatenate([ctx, [mem[0] if len(mem) else 0]]).astype(np.int32)
    km = F.kind_mass(*m.W.t(), *m.G(), seq, len(seq) - 1, 0, k, m.tshare[k])
    worst = max(worst, abs(tot - km) / max(km, 1e-12))
    print("kind %3d: sum over its %5d words %.6g, kind_mass %.6g" % (k, len(mem), tot, km))
# all words sum to 1 under the full model
p = int(rng.randint(10, len(held) - 10))
ctx = held[p - 6:p].astype(np.int32)
tot = 0.0
for lo in range(0, m.V, 20000):
    for w in range(lo, min(m.V, lo + 20000)):
        seq = np.concatenate([ctx, [w]]).astype(np.int32)
        tot += 2.0 ** m.score_ids(seq)[-1]
print("sum of P over all %d spellings: %.6f | worst relative gap of kind_mass %.2e" % (m.V, tot, worst))
