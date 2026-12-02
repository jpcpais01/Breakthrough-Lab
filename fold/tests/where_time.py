"""Where a counter's time goes: python tests/where_time.py WORDS KINDS   (FOLD_STREAM as usual)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import data as D, fold as F

spent = {}


def timed(name, f):
    def g(*a, **k):
        t = time.time()
        r = f(*a, **k)
        spent[name] = spent.get(name, 0.0) + time.time() - t
        return r
    return g


F.K.learn = timed("sorting the words into kinds", F.K.learn)
F.K.coarsen = timed("grouping the kinds coarsely", F.K.coarsen)
F.K.Endings = timed("endings of rare words", F.K.Endings)
F.count_words = timed("counting exact words", F.count_words)
F.count_kinds = timed("counting kinds", F.count_kinds)
F.RL.tops = timed("laying out what the kinds' counter sees", F.RL.tops)
n = int(sys.argv[1])
C = int(sys.argv[2]) if len(sys.argv) > 2 else 400
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts, n)
t0 = time.time()
m = F.Fold(train, words, C=C, rules=None, log=lambda *a: None)
total = time.time() - t0
print("%d words, %d kinds: %.0f s in all" % (len(train), m.C, total))
for k, v in sorted(spent.items(), key=lambda kv: -kv[1]):
    print("  %-42s %6.1f s  %4.0f%%" % (k, v, 100 * v / total))
print("  %-42s %6.1f s  %4.0f%%" % ("the rest (tables, word lists)", total - sum(spent.values()), 100 * (total - sum(spent.values())) / total))
print("  word table %.0f%% of 2^%d, kinds table %.0f%% of 2^%d" % (100 * m.W.fill(), np.log2(len(m.W.keys)), 100 * m.K.fill(), np.log2(len(m.K.keys))))
