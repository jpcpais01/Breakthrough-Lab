"""Learn the folding rules on the kind stream, print them, and fold a few sentences.

    python tests/rules_look.py [theta] [rounds] [minpair]
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, kinds as K, rules as R

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
C = 400
path = os.path.join(D.DATA, "kinds_%d_%d.npy" % (len(train), C))
kind = np.load(path)
counts = np.bincount(train, minlength=len(words)).astype(np.float64)
Ck = int(kind.max()) + 1
ks = kind[train].astype(np.int32)
is_end = np.zeros(Ck + 1, dtype=np.bool_)
for w in (".", "?", "!"):
    is_end[kind[words.index(w)]] = True
theta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 6
minpair = int(sys.argv[3]) if len(sys.argv) > 3 else 20
t0 = time.time()
T, G, NP, RD = R.learn(ks, is_end, Ck, rounds=rounds, theta=theta, minpair=minpair)
print("rules: %d, %.0f s" % ((T >= 0).sum(), time.time() - t0))
nm = R.names(words, kind, counts, Ck)
print(R.show(T, G, NP, nm, top=120, R=RD))
tag = sys.argv[4] if len(sys.argv) > 4 else "look"
np.save(os.path.join(D.DATA, "rules_%s_%d_%d.npy" % (tag, len(train), C)), T)
idx = np.argwhere(T >= 0)
how = {}
for a, b in idx:
    h = "drops the left" if T[a, b] == b else ("drops the right" if T[a, b] == a else "new")
    how[h] = how.get(h, 0) + NP[a, b]
print("folds by kind of result (weighted by use):", {k: int(v) for k, v in how.items()})
X = np.zeros((len(ks), R.XMAX + 1), dtype=np.int16)
R.tops(ks, T, is_end, Ck, X)
print("items in sight (of %d): %.2f on average" % (R.XMAX, (X[:, 1:] < Ck).sum(1).mean()))
wid = {w: i for i, w in enumerate(words)}


def demo(sent):
    toks = sent.split()
    stack = np.zeros(R.DEPTH, dtype=np.int32)
    d = 0
    out = []
    for w in toks:
        k = kind[wid[w]] if w in wid else 0
        d = R.push(stack, d, k, T, is_end)
        out.append("%12s -> %s" % (w, " | ".join(nm[stack[j]].split("/")[0] for j in range(d))))
    print("\n".join(out))
    print()


for s in ("the keys to the cabinet are on the table", "those upset doctors forgot the old man",
          "the boys that the teacher likes are here", "she can not see herself in the mirror",
          "who did the woman see yesterday", "look at these big red dogs", "i saw that heavy wooden door near the house yesterday"):
    demo(s)
