"""A home-made agreement probe, so that BLiMP's dev half is looked at rarely.

Sentences are built from frames and from nouns found in the training
text by their form (word and word+s both seen) and the company they
keep. Every kind of pair has its mirror, so "prefer the more frequent
word" scores 50%.

    near:   this/these + noun            the noun + is/are
    adj:    this/these + adjective + noun
    far:    the nouns near the noun are / the noun that the nouns like is ...
"""
import numpy as np


def number_nouns(train, words):
    """(singular id, plural id, count of the rarer form) for regular nouns."""
    V = len(words)
    wid = {w: i for i, w in enumerate(words)}
    uni = np.bincount(train, minlength=V)
    prev = np.concatenate(([0], train[:-1]))

    def after(ws):
        mask = np.isin(prev, [wid[w] for w in ws if w in wid])
        return np.bincount(train[mask], minlength=V)
    sg_ctx = after(["a", "an", "this", "that", "the", "one", "every"])
    pl_ctx = after(["these", "those", "two", "three", "many", "some", "the", "all"])
    verbish = after(["to", "can", "will", "i", "you", "we", "they", "he", "she", "it", "don't"])
    out = []
    for w, i in wid.items():
        if not w.isalpha() or len(w) < 3 or w.endswith("s"):
            continue
        j = wid.get(w + "s")
        if j is None or uni[i] < 5 or uni[j] < 5:
            continue
        if sg_ctx[i] < 0.25 * uni[i] or pl_ctx[j] < 0.2 * uni[j]:
            continue
        if verbish[i] > 0.1 * uni[i] or verbish[j] > 0.1 * uni[j]:
            continue
        out.append((i, j, int(min(uni[i], uni[j]))))
    return out


ADJ = ("big", "little", "old", "new", "red", "nice", "small", "good", "funny", "pretty", "strange", "famous",
       "heavy", "wooden", "ancient", "tiny", "broken", "expensive", "popular", "yellow")

NEAR = (
    ("look at this {s} .", "look at this {p} ."),
    ("look at these {p} .", "look at these {s} ."),
    ("look at this {s} .", "look at these {s} ."),
    ("look at these {p} .", "look at this {p} ."),
    ("the {s} is here .", "the {s} are here ."),
    ("the {p} are here .", "the {p} is here ."),
    ("that {s} was good .", "that {s} were good ."),
    ("those {p} were good .", "those {p} was good ."),
)
WITH_ADJ = (
    ("look at this {a} {s} .", "look at this {a} {p} ."),
    ("look at these {a} {p} .", "look at these {a} {s} ."),
    ("look at this {a} {s} .", "look at these {a} {s} ."),
    ("look at these {a} {p} .", "look at this {a} {p} ."),
    ("i saw that {a} {s} .", "i saw those {a} {s} ."),
    ("i saw those {a} {p} .", "i saw that {a} {p} ."),
)
FAR = (
    ("the {p} near the {s2} are here .", "the {p} near the {s2} is here ."),
    ("the {s} near the {p2} is here .", "the {s} near the {p2} are here ."),
    ("the {p} of the {s2} were good .", "the {p} of the {s2} was good ."),
    ("the {s} of the {p2} was good .", "the {s} of the {p2} were good ."),
    ("the {p} that the {s2} likes are here .", "the {p} that the {s2} likes is here ."),
    ("the {s} that the {p2} like is here .", "the {s} that the {p2} like are here ."),
    ("the {p} behind the old {s2} have been here .", "the {p} behind the old {s2} has been here ."),
    ("the {s} behind the old {p2} has been here .", "the {s} behind the old {p2} have been here ."),
)


def run(model, train, words, per_band=100, seed=0):
    """Accuracy by frame group and by how rare the noun is."""
    nouns = number_nouns(train, words)
    rng = np.random.RandomState(seed)
    bands = (("rare", 5, 30), ("mid", 30, 300), ("common", 300, 10 ** 9))
    res = {}
    common = [n for n in nouns if n[2] >= 300]
    for bname, lo, hi in bands:
        pool = [n for n in nouns if lo <= n[2] < hi]
        pick = [pool[k] for k in rng.permutation(len(pool))[:per_band]]
        for gname, frames in (("near", NEAR), ("adj", WITH_ADJ), ("far", FAR)):
            ok = 0
            n = 0
            for s, p, _ in pick:
                o = common[rng.randint(len(common))]
                a = ADJ[rng.randint(len(ADJ))]
                for good, bad in frames:
                    f = dict(s=words[s], p=words[p], a=a, s2=words[o[0]], p2=words[o[1]])
                    g = model.score_words(["."] + good.format(**f).split()).sum()
                    b = model.score_words(["."] + bad.format(**f).split()).sum()
                    ok += g > b
                    n += 1
            res["%s/%s" % (gname, bname)] = ok / max(1, n)
    for g in ("near", "adj", "far"):
        res[g] = float(np.mean([res["%s/%s" % (g, b[0])] for b in bands]))
    res["MEAN"] = float(np.mean([res[g] for g in ("near", "adj", "far")]))
    return res


def line(res):
    return "probe %.3f | near %.2f  adj %.2f  far %.2f | far by noun: rare %.2f mid %.2f common %.2f" % (
        res["MEAN"], res["near"], res["adj"], res["far"], res["far/rare"], res["far/mid"], res["far/common"])
