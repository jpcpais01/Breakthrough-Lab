"""Show how a rule table folds a few sentences: the stack after every word.

    python tests/stack_look.py data/rules_s1.npy ["a sentence" ...]
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, rules as R

SENT = ("the keys to the cabinet are on the table .", "the boys that the teacher likes are here .",
        "look at these big red dogs .", "i know what the old man near the house had found .",
        "she can not see herself in the mirror .", "the dog that chased the cats was very funny .",
        "who did the woman see yesterday ?", "i saw that heavy wooden door near the house yesterday .")


def setup(C0=400):
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts)
    kind = np.load(os.path.join(D.DATA, "kinds_%d_%d.npy" % (len(train), C0)))
    C = int(kind.max()) + 1
    counts = np.bincount(train, minlength=len(words)).astype(np.float64)
    nm = R.names(words, kind, counts, C, per=2)
    nm = nm + [x + "+" for x in nm] + ["-"]
    is_end = np.zeros(2 * C + 1, dtype=np.bool_)
    wid = {w: i for i, w in enumerate(words)}
    for w in (".", "?", "!"):
        is_end[kind[wid[w]]] = True
    return train, words, wid, kind, C, nm, is_end


def look(T, sent, wid, kind, C, nm, is_end, log=print):
    toks = ["."] + sent.split()
    ks = np.array([kind[wid[w]] if w in wid else 0 for w in toks], dtype=np.int32)
    X = np.zeros((len(ks) + 1, R.WIDTH), dtype=np.int16)
    ks2 = np.concatenate((ks, ks[:1]))
    R.tops(ks2, T, is_end, 2 * C, X)
    for t in range(1, len(toks)):
        row = X[t + 1]
        items = [nm[row[j]].split("/")[0] + ("+" if C <= row[j] < 2 * C else "") for j in range(R.XMAX, 0, -1) if row[j] < 2 * C]
        log("%12s   %s" % (toks[t], " | ".join(items)))
    log("")


if __name__ == "__main__":
    train, words, wid, kind, C, nm, is_end = setup()
    T = np.load(sys.argv[1])
    for s in (sys.argv[2:] or SENT):
        look(T, s, wid, kind, C, nm, is_end)
