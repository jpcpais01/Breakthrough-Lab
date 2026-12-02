"""Where the adjective probe is lost ("look at these big dogs / dog").

For every frame: is the kinds model right, how much of the margin is the kind part and how
much the word inside the kind, and what a PRODUCT of two counted guesses would say (the kind
one back and the kind two back each give a guess over the next kind; multiply and renormalise).
A mixture (back-off) can not push a kind below the share its lower levels hand down;
a product can: one "never" is enough. No exam is looked at.

    python tests/adj_parts.py
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, probe as PR

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
C = int(model.kind.max()) + 1
ks = model.kind[train].astype(np.int64)
uni = np.bincount(ks, minlength=C).astype(float)
p0 = uni / uni.sum()
b1 = np.bincount(ks[:-1] * C + ks[1:], minlength=C * C).reshape(C, C).astype(float)
b2 = np.bincount(ks[:-2] * C + ks[2:], minlength=C * C).reshape(C, C).astype(float)
b3 = np.bincount(ks[:-3] * C + ks[3:], minlength=C * C).reshape(C, C).astype(float)
A = 1.0


def guess(tab, k):
    return (tab[k] + A * p0) / (uni[k] + A)


def product(kk, i, reach):
    """log2 guess over the next kind at place i: product of the guesses of the last `reach` kinds."""
    s = np.log2(guess(b1, kk[i - 1]))
    for d, tab in ((2, b2), (3, b3)):
        if d <= reach and i - d >= 0:
            s = s + np.log2(guess(tab, kk[i - d])) - np.log2(p0)
    m = s.max()
    return s - (m + np.log2(np.exp2(s - m).sum()))


def read(toks):
    ids = model.ids(["."] + toks)
    parts = np.empty((len(ids) - 1, 2))
    model.score_ids(ids, parts)
    kk = model.kind[ids].astype(np.int64)
    kk = np.minimum(kk, C - 1)
    pr = [np.array([product(kk, i, r)[kk[i]] for i in range(1, len(kk))]) for r in (2, 3)]
    return parts, pr, kk


nouns = PR.number_nouns(train, words)
rng = np.random.RandomState(1)
bands = (("rare", 5, 30), ("mid", 30, 300), ("common", 300, 10 ** 9))
names = ("this A s / this A p", "these A p / these A s", "this A s / these A s", "these A p / this A p",
         "that A s / those A s", "those A p / that A p")
rows = {}
same = 0
tot = 0
shown = 0
for bname, lo, hi in bands:
    pool = [x for x in nouns if lo <= x[2] < hi]
    pick = [pool[k] for k in rng.permutation(len(pool))[:100]]
    for s, p, _ in pick:
        a = PR.ADJ[rng.randint(len(PR.ADJ))]
        same += model.kind[s] == model.kind[p]
        tot += 1
        for fi, (good, bad) in enumerate(PR.WITH_ADJ):
            f = dict(s=words[s], p=words[p], a=a)
            pg, qg, kg = read(good.format(**f).split())
            pb, qb, kb = read(bad.format(**f).split())
            mk = pg[:, 0].sum() - pb[:, 0].sum()
            mw = pg[:, 1].sum() - pb[:, 1].sum()
            m2 = qg[0].sum() - qb[0].sum()
            m3 = qg[1].sum() - qb[1].sum()
            rows.setdefault((fi, bname), []).append((mk + mw, mk, mw, m2, m2 + mw, m3 + mw, 0.5 * (mk + m2) + mw))
            if shown < 12 and mk + mw < 0 and bname != "rare":
                shown += 1
                print("lost: %-34s | %-34s kind %+5.1f word %+5.1f product %+5.1f | kinds %s / %s" % (
                    good.format(**f), bad.format(**f), mk, mw, m2, kg[3:6].tolist(), kb[3:6].tolist()))
print("nouns whose two numbers share a kind: %d of %d" % (same, tot))
print("%-24s %-7s %6s %6s %6s | %6s %6s %6s %6s | mean margins: kind word product" % (
    "frame", "nouns", "model", "kinds", "words", "prod", "prod+w", "prod3+w", "both+w"))
allr = []
for fi in range(len(names)):
    for bname, _, _ in bands:
        r = np.array(rows[(fi, bname)])
        allr.append(r)
        print("%-24s %-7s %6.2f %6.2f %6.2f | %6.2f %6.2f %6.2f %6.2f | %+5.1f %+5.1f %+5.1f" % (
            names[fi], bname, (r[:, 0] > 0).mean(), (r[:, 1] > 0).mean(), (r[:, 2] > 0).mean(),
            (r[:, 3] > 0).mean(), (r[:, 4] > 0).mean(), (r[:, 5] > 0).mean(), (r[:, 6] > 0).mean(),
            r[:, 1].mean(), r[:, 2].mean(), r[:, 3].mean()))
r = np.concatenate(allr)
print("ALL: model %.3f | kinds alone %.3f | words alone %.3f | product alone %.3f | product + words %.3f | "
      "product of 3 + words %.3f | half kinds half product + words %.3f" % tuple((r[:, j] > 0).mean() for j in range(7)))
