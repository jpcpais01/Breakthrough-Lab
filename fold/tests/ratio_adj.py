"""The adjective probe frame by frame for the chain of ratios: kind part and word part of every margin.

    python tests/ratio_adj.py "a,a_pair,w2,w34,wfar,pool" ...
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, probe as PR, ratio as RT

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
nouns = PR.number_nouns(train, words)
names = ("this A s / this A p", "these A p / these A s", "this A s / these A s", "these A p / this A p",
         "that A s / those A s", "those A p / that A p")
bands = (("rare", 5, 30), ("mid", 30, 300), ("common", 300, 10 ** 9))


def parts_of(m, toks):
    ids = model.ids(["."] + toks)
    p = np.empty((len(ids) - 1, 2))
    m.score_ids(ids, p)
    return p


def run(m, tag, show=0):
    rng = np.random.RandomState(1)
    rows = {}
    for bname, lo, hi in bands:
        pool = [x for x in nouns if lo <= x[2] < hi]
        pick = [pool[k] for k in rng.permutation(len(pool))[:100]]
        for s, p, _ in pick:
            a = PR.ADJ[rng.randint(len(PR.ADJ))]
            for fi, (good, bad) in enumerate(PR.WITH_ADJ):
                f = dict(s=words[s], p=words[p], a=a)
                pg, pb = parts_of(m, good.format(**f).split()), parts_of(m, bad.format(**f).split())
                mk, mw = pg[:, 0].sum() - pb[:, 0].sum(), pg[:, 1].sum() - pb[:, 1].sum()
                rows.setdefault((fi, bname), []).append((mk + mw, mk, mw))
                if show and mk + mw < 0 and bname == "common" and fi < 2:
                    show -= 1
                    print("   lost: %-30s | %-30s kind %+5.1f word %+5.1f | kind by place %s | word by place %s" % (
                        good.format(**f), bad.format(**f), mk, mw, np.round(pg[:, 0] - pb[:, 0], 1).tolist(), np.round(pg[:, 1] - pb[:, 1], 1).tolist()))
    print(tag)
    allr = []
    for fi in range(len(names)):
        line = "  %-24s" % names[fi]
        for bname, _, _ in bands:
            r = np.array(rows[(fi, bname)])
            allr.append(r)
            line += " | %-6s all %.2f kind %.2f word %.2f (mean %+5.1f %+5.1f)" % (bname, (r[:, 0] > 0).mean(), (r[:, 1] > 0).mean(), (r[:, 2] > 0).mean(), r[:, 1].mean(), r[:, 2].mean())
        print(line)
    r = np.concatenate(allr)
    print("  ALL: %.3f | kind part alone %.3f | word part alone %.3f" % tuple((r[:, j] > 0).mean() for j in range(3)), flush=True)


run(model, "kinds only", show=0)
for arg in sys.argv[1:]:
    v6 = [float(x) for x in arg.split(",")]
    v = RT.Ratio(model, train, *v6[:5], pool=int(v6[5]))
    run(v, "chain " + arg, show=8)
