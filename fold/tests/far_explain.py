"""Word by word: the kinds model's bits and the far words' correction, for pairs of sentences.

    python tests/far_explain.py data/far_x.npz "good sentence|bad sentence" ...
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, far as FA

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
z = np.load(sys.argv[1])
L, G = z["L"], z["G"]
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
far = FA.Far(model, L, G, L.shape[1] > 1)
cnt = np.bincount(train, minlength=len(words))
def members(k, n=6):
    ix = np.nonzero(model.kind[:len(cnt)] == k)[0]
    return "/".join(words[i] for i in ix[np.argsort(-cnt[ix])[:n]])
for arg in sys.argv[2:]:
    for s in arg.split("|"):
        toks = ["."] + s.split()
        ids = model.ids(toks)
        p0 = np.empty((len(ids) - 1, 2)); model.score_ids(ids, p0)
        p1 = np.empty((len(ids) - 1, 2)); far.score_ids(ids, p1)
        print("%8.2f -> %8.2f  %s" % (p0.sum(), p1.sum(), s))
        print("      " + "  ".join("%s %.1f%+.1f" % (t, a, b - a) for t, a, b in zip(toks[1:], p0[:, 0], p1[:, 0])))
    print()
if os.environ.get("CELLS"):
    for spec in os.environ["CELLS"].split(";"):
        f, p, k = spec.split(",")
        kf, kp, kk = (int(model.kind[model.wid[w]]) for w in (f, p, k))
        print("far %s [%s]  last %s [%s]  next %s [%s]:  two back L %+.2f G %+.2f | further L %+.2f G %+.2f" % (
            f, members(kf), p, members(kp), k, members(kk), L[0, kf, kp, kk], G[0, kf, kk], L[1, kf, kp, kk], G[1, kf, kk]))
