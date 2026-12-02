"""The counting models on the sentences of tests/context_bits.py, every sentence read alone.

    python tests/context_bits_kinds.py [sentences]
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, product as P

limit = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
ends = set(i for i, w in enumerate(words) if w in (".", "?", "!"))
sents, cur = [], []
for i in held.tolist():
    cur.append(i)
    if i in ends:
        sents.append(cur)
        cur = []
rng = np.random.RandomState(0)
pick = [sents[k] for k in rng.permutation(len(sents))[:limit]]
n = sum(len(s) for s in pick)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
prod = P.Product(model, train, 2.0, 0.4, 8, 2, 2, 0.3)
print("%d sentences, %d words" % (len(pick), n), flush=True)
for name, m in (("kinds only (4 words back)", model), ("product back-off (kinds up to 8 back vote)", prod)):
    tot = 0.0
    late = [0.0, 0]
    parts = np.zeros(2)
    for s in pick:
        ids = m.ids(["."] + [words[i] for i in s])
        p = np.empty((len(ids) - 1, 2))
        b = -m.score_ids(ids, p)
        tot += float(b.sum())
        late[0] += float(b[5:].sum())
        late[1] += max(0, len(b) - 5)
        parts -= p.sum(0)
    print("%s: %.4f bits per word (kind %.3f + word inside the kind %.3f) | words past the fifth of their sentence: %.4f" % (
        name, tot / n, parts[0] / n, parts[1] / n, late[0] / max(1, late[1])), flush=True)
