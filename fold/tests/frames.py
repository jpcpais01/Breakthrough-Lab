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


def frames_plain(model, train, words, per=150, seed=0, log=print):
    """As frames, for a model that only offers score_words (the transformer): the same nouns and adjectives."""
    nouns = PR.number_nouns(train, words)
    rng = np.random.RandomState(seed)
    pool = [n for n in nouns if n[2] >= 30]
    common = [n for n in nouns if n[2] >= 300]
    pick = [pool[k] for k in rng.permutation(len(pool))[:per]]
    for gname, fr in (("near", PR.NEAR), ("adj", PR.WITH_ADJ), ("far", PR.FAR)):
        for good, bad in fr:
            ok = 0; m = 0.0
            for s, p, _ in pick:
                o = common[rng.randint(len(common))]
                a = PR.ADJ[rng.randint(len(PR.ADJ))]
                f = dict(s=words[s], p=words[p], a=a, s2=words[o[0]], p2=words[o[1]])
                g = model.score_words(["."] + good.format(**f).split()).sum()
                b = model.score_words(["."] + bad.format(**f).split()).sum()
                ok += g > b
                m += g - b
            log("%-5s %.2f  margin %+6.2f   %s  /  %s" % (gname, ok / len(pick), m / len(pick), good, bad))


VT = ("found", "took", "bought", "broke", "made", "liked", "wanted", "brought", "lost", "kept", "used", "loved")
MX = ("i know", "she knew", "he remembered", "they forgot", "we know", "he knows")
GAP = (
    ("{m} what the {s} {v} .", "{m} that the {s} {v} ."),
    ("{m} that the {s} {v} the {s2} .", "{m} what the {s} {v} the {s2} ."),
    ("{m} what the {s} had {v} .", "{m} that the {s} had {v} ."),
    ("{m} that the {s} had {v} the {s2} .", "{m} what the {s} had {v} the {s2} ."),
    ("{m} what the {a} {s} near the {s2} had {v} .", "{m} that the {a} {s} near the {s2} had {v} ."),
    ("{m} that the {a} {s} near the {s2} had {v} the {s2} .", "{m} what the {a} {s} near the {s2} had {v} the {s2} ."),
)


def gaps(model, train, words, per=150, seed=0, log=print):
    """Does the model know that 'what' leaves a hole and 'that' does not? Mirror pairs: always
    preferring one of the two words scores 50%."""
    nouns = PR.number_nouns(train, words)
    rng = np.random.RandomState(seed)
    common = [n for n in nouns if n[2] >= 300]
    tot = []
    for good, bad in GAP:
        ok = 0
        for _ in range(per):
            n1 = common[rng.randint(len(common))]
            n2 = common[rng.randint(len(common))]
            f = dict(s=words[n1[0]], s2=words[n2[0]], a=PR.ADJ[rng.randint(len(PR.ADJ))], v=VT[rng.randint(len(VT))],
                     m=MX[rng.randint(len(MX))])
            g = model.score_words(["."] + good.format(**f).split()).sum()
            b = model.score_words(["."] + bad.format(**f).split()).sum()
            ok += g > b
        tot.append(ok / per)
        log("gap   %.2f   %s  /  %s" % (ok / per, good, bad))
    log("gap mean %.3f" % np.mean(tot))
    return float(np.mean(tot))
