"""Per frame: how often the right sentence wins, and the mean margin in bits split into
the kind part and the word-within-kind part."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, probe as PR


def frames(model, train, words, per=150, seed=0, log=print):
    nouns = PR.number_nouns(train, words)
    rng = np.random.RandomState(seed)
    pool = [n for n in nouns if n[2] >= 30]
    common = [n for n in nouns if n[2] >= 300]
    pick = [pool[k] for k in rng.permutation(len(pool))[:per]]
    for gname, fr in (("near", PR.NEAR), ("adj", PR.WITH_ADJ), ("far", PR.FAR)):
        for good, bad in fr:
            ok = 0; mk = 0.0; mw = 0.0
            for s, p, _ in pick:
                o = common[rng.randint(len(common))]
                a = PR.ADJ[rng.randint(len(PR.ADJ))]
                f = dict(s=words[s], p=words[p], a=a, s2=words[o[0]], p2=words[o[1]])
                pg = np.empty((len(good.split()), 2)); pb = np.empty((len(bad.split()), 2))
                g = model.score_ids(model.ids(["."] + good.format(**f).split()), pg).sum()
                b = model.score_ids(model.ids(["."] + bad.format(**f).split()), pb).sum()
                ok += g > b
                mk += pg[:, 0].sum() - pb[:, 0].sum()
                mw += pg[:, 1].sum() - pb[:, 1].sum()
            log("%-5s %.2f  kind %+6.2f  word %+6.2f   %s  /  %s" % (gname, ok / len(pick), mk / len(pick), mw / len(pick), good, bad))


if __name__ == "__main__":
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts)
    model = F.Fold(train, words, C=400, rules=None, witnesses=F.WITNESSES, bits_k=25)
    model.product = True
    model.lam = np.array([.4, .4, .4, .4])
    frames(model, train, words)
