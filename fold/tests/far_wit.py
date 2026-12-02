"""At the verb of the far frames: what does each witness say (bits for the right verb's kind
minus bits for the wrong one), averaged over nouns."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, probe as PR

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
W = F.WITNESSES + (((3, 2, 1, 1), (0, 0, 0, 0)), ((6, 5, 4, 3), (0, 0, 0, 0)), ((4, 3, 2, 1), (1, 1, 1, 1)), ((5, 4, 3, 2), (0, 0, 0, 0)))
model = F.Fold(train, words, C=400, rules=None if len(sys.argv) < 2 else np.load(sys.argv[1]), witnesses=W, bits_k=25)
nouns = PR.number_nouns(train, words)
rng = np.random.RandomState(0)
pool = [n for n in nouns if n[2] >= 30]
common = [n for n in nouns if n[2] >= 300]
pick = [pool[k] for k in rng.permutation(len(pool))[:150]]
for good, bad in PR.FAR + PR.WITH_ADJ[:2]:
    g, b = good.split(), bad.split()
    pos = [i for i in range(len(g)) if g[i] != b[i]][0]
    m = np.zeros(len(W)); n = 0
    for s, p, _ in pick:
        o = common[rng.randint(len(common))]
        f = dict(s=words[s], p=words[p], a="old", s2=words[o[0]], p2=words[o[1]])
        pg = model.witness_probs(model.ids(["."] + good.format(**f).split()))[pos]
        pb = model.witness_probs(model.ids(["."] + bad.format(**f).split()))[pos]
        m += np.log2(pg) - np.log2(pb); n += 1
    print(" ".join("%+5.2f" % x for x in m / n), "  ", good)
