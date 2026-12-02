"""Print, for the most frequent pairs, the kinds whose company they keep."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rules as R, company as CO
import stack_look as SL
train, words, wid, kind, C, nm, is_end = SL.setup()
NI = 2 * C
T = np.full((NI, NI), -1, dtype=np.int32)
if len(sys.argv) > 1 and sys.argv[1] != "none":
    T0 = np.load(sys.argv[1]); T[:T0.shape[0], :T0.shape[1]] = T0
ks = kind[train].astype(np.int32)
X = np.zeros((len(ks), R.WIDTH), dtype=np.int16)
R.tops(ks, T, is_end, NI, X)
pairs, cnt, D, DL, DR = CO.company(ks, X, C, T, is_end, 100)
print("%d pairs" % len(pairs))
best = np.argsort(D, axis=1)[:, :3]
order = np.argsort(-cnt)
sel = list(order[:60])
want = [("the", "keys"), ("the", "dog"), ("near", "house"), ("of", "water"), ("very", "funny"), ("big", "dog"), ("these", "dogs"),
        ("is", "going"), ("want", "to"), ("he", "likes"), ("can", "see"), ("in", "london"), ("that", "he"), ("dogs", "are")]
pid = {(a, b): i for i, (a, b) in enumerate(pairs)}
for w1, w2 in want:
    i = pid.get((kind[wid[w1]], kind[wid[w2]]))
    if i is not None:
        sel.append(i)
for i in sel:
    a, b = pairs[i]
    print("%8d  [%s] [%s]  ->  %s" % (cnt[i], nm[a], nm[b], "   ".join(
        "%s%s %.2f (%.2f+%.2f)" % ("=B " if z == b else ("=A " if z == a else ""), nm[z], D[i, z], DL[i, z], DR[i, z]) for z in best[i])))
dmin = D[np.arange(len(pairs)), best[:, 0]]
print("distance to the nearest kind: quartiles %s" % np.percentile(dmin, [10, 25, 50, 75, 90]).round(2))
zb = best[:, 0]
print("nearest is B: %.2f, is A: %.2f, another kind: %.2f" % ((zb == pairs[:, 1]).mean(), (zb == pairs[:, 0]).mean(),
      ((zb != pairs[:, 1]) & (zb != pairs[:, 0])).mean()))
