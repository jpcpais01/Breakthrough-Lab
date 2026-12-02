"""Learn the folding rules on the kind stream and print them."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, kinds as K, rules as R

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
C = 400
path = os.path.join(D.DATA, "kinds_%d_%d.npy" % (len(train), C))
if os.path.exists(path):
    kind = np.load(path)
else:
    kind, _, _ = K.learn(train, words, C=C)
    np.save(path, kind)
counts = np.bincount(train, minlength=len(words)).astype(np.float64)
Ck = int(kind.max()) + 1
ks = kind[train]
is_end = np.zeros(Ck, dtype=np.bool_)
for w in (".", "?", "!"):
    is_end[kind[words.index(w)]] = True
theta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
t0 = time.time()
T, G, NP, info = R.learn(ks, is_end, Ck, rounds=rounds, theta=theta)
print("rules: %d, %.0f s" % ((T >= 0).sum(), time.time() - t0), info)
nm = R.names(words, kind, counts, Ck)
print(R.show(T, G, NP, nm, top=70))
np.save(os.path.join(D.DATA, "rules_%d_%d.npy" % (len(train), C)), T)
# how much does the text shrink
ctx = np.full((len(ks), R.NCTX), -1, dtype=np.int32); dep = np.zeros(len(ks), dtype=np.int32)
R.fold_contexts(ks, T, is_end, ctx, dep)
head = lambda a, b: "head-last" if T[a, b] == b else ("head-first" if T[a, b] == a else "other")
idx = np.argwhere(T >= 0)
kinds_of = {}
for a, b in idx:
    kinds_of[head(a, b)] = kinds_of.get(head(a, b), 0) + NP[a, b]
print("folds by where the result comes from (weighted by use):", {k: int(v) for k, v in kinds_of.items()})
# example sentences
def demo(sent):
    toks = sent.split()
    stack = np.zeros(R.DEPTH, dtype=np.int32); d = 0
    out = []
    for w in toks:
        k = kind[words.index(w)] if w in words else 0
        d = R.push(stack, d, k, T, is_end)
        out.append("%s -> %s" % (w, " | ".join(nm[stack[j]].split("/")[0] for j in range(d))))
    print("\n".join(out)); print()
for s in ("the keys to the cabinet are on the table", "those upset doctors forgot the old man", "the boys that the teacher likes are here",
          "she can not see herself in the mirror", "who did the woman see yesterday"):
    demo(s)
