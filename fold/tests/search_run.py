"""Earn the folds on the 10M words and save the rule table.

    python tests/search_run.py tag [rounds] [minpair] [batches] [step]
"""
import sys, os, time, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, rules as R, search as S

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
C0 = 400
kind = np.load(os.path.join(D.DATA, "kinds_%d_%d.npy" % (len(train), C0)))
C = int(kind.max()) + 1
NI = 2 * C
ks = kind[train].astype(np.int32)
is_end = np.zeros(NI + 1, dtype=np.bool_)
wid = {w: i for i, w in enumerate(words)}
for w in (".", "?", "!"):
    is_end[kind[wid[w]]] = True
gmap = np.arange(NI + 1, dtype=np.int32)[None, :].repeat(3, 0)
tag = sys.argv[1]
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
minpair = int(sys.argv[3]) if len(sys.argv) > 3 else 100
batches = int(sys.argv[4]) if len(sys.argv) > 4 else 6
step = int(sys.argv[5]) if len(sys.argv) > 5 else 5
start = np.load(sys.argv[6]) if len(sys.argv) > 6 else None
t0 = time.time()
T, score, used, info = S.learn(ks, is_end, C, gmap, rounds=rounds, minpair=minpair, batches=batches, step=step, T=start,
                               log=lambda *a: print(*a, flush=True))
np.save(os.path.join(D.DATA, "rules_%s.npy" % tag), T)
json.dump({"info": info, "seconds": time.time() - t0}, open(os.path.join(D.DATA, "rules_%s.json" % tag), "w"))
counts = np.bincount(train, minlength=len(words)).astype(np.float64)
nm = R.names(words, kind, counts, C)
nm = nm + [x + "+" for x in nm]
print(R.show_rules(T, score, used, nm, top=80))
a_, b_ = np.nonzero(T >= 0)
z_ = T[a_, b_]
left = z_ == b_
print("left item folds into the right: %d rules (%d places); left item takes the right in: %d rules (%d places)" % (
    left.sum(), used[a_[left], b_[left]].sum(), (~left).sum(), used[a_[~left], b_[~left]].sum()))
