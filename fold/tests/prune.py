"""Rules on trial with the real predictor: count on the first half of the text, guess the second
half with the folded stack and with the plain words, and give each place's gain or loss to the
rule that made the nearest folded item in sight. Rules that lose are dropped; repeat.

    python tests/prune.py data/rules_in.npy data/rules_out.npy [rounds]
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, rules as R, kinds as K

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
C0 = 400
kind = np.load(os.path.join(D.DATA, "kinds_%d_%d.npy" % (len(train), C0)))
C = int(kind.max()) + 1
NI = 2 * C
ks = kind[train].astype(np.int32)
n = len(ks)
cut = n // 2
is_end = np.zeros(NI + 1, dtype=np.bool_)
wid = {w: i for i, w in enumerate(words)}
for w in (".", "?", "!"):
    is_end[kind[wid[w]]] = True
import chain as CH
Q = R.HQ
VIEW = {"pure": CH.suffix((4, 3, 2, 1), (0, 0, 0, 0)), "head": CH.suffix((Q + 4, Q + 3, Q + 2, Q + 1), (0, 0, 0, 0))}[os.environ.get("VIEW", "head")]
off, gran, lens, fullv, nlev = CH.stack_specs([VIEW])
gmap = np.arange(NI + 1, dtype=np.int32)[None, :]


def logp(T):
    X = np.zeros((n, R.WIDTH), dtype=np.int16)
    W = np.full((n, R.XMAX + 1), -1, dtype=np.int32)
    R.tops_who(ks, T, is_end, NI, X, W)
    size = 1 << 25
    tab = [np.zeros((1, size), dtype=np.uint64)] + [np.zeros((1, size), dtype=np.int32) for _ in range(5)] + [np.zeros((1, lens.shape[1] + 1, 6), dtype=np.int64)]
    F.count_kinds(*tab, ks, X, off, gran, lens, nlev, gmap, fullv, 0, cut)
    out = np.empty((n - cut, 1))
    F.kind_probs(*tab, ks, X, off, gran, lens, nlev, gmap, C, cut, n, out)
    return np.log2(out[:, 0]), W


def full(T0):
    T = np.full((NI, NI), -1, dtype=np.int32)
    T[:T0.shape[0], :T0.shape[1]] = T0
    return T


if __name__ == "__main__":
    T = full(np.load(sys.argv[1]).astype(np.int32))
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    t0 = time.time()
    raw, _ = logp(np.full((NI, NI), -1, dtype=np.int32))
    print("plain: %.4f bits per kind" % (-raw.mean()), flush=True)
    for r in range(rounds):
        lp, W = logp(T)
        delta = lp - raw
        score = np.zeros(NI * NI)
        used = np.zeros(NI * NI)
        R.charge(W, delta, cut, n, 4, score, used)
        live = np.nonzero(T.ravel() >= 0)[0]
        bad = live[score[live] <= 0]
        print("round %d: %d rules, folded %.4f bits (plain %.4f); in sight of a fold: %.1f%% of places; %d rules lose; %.0f s" % (
            r, len(live), -lp.mean(), -raw.mean(), 100 * used.sum() / len(delta), len(bad), time.time() - t0), flush=True)
        # by family
        G = score.reshape(NI, NI); U = used.reshape(NI, NI)
        a_, b_ = np.nonzero(T >= 0)
        z_ = T[a_, b_]
        fam = np.where(z_ == b_, 0, np.where(z_ == a_, 1, np.where(z_ == a_ + C, 2, 3)))
        for f, nmf in enumerate(("drops the left", "drops the right", "takes in (mark)", "other")):
            m = fam == f
            if m.any():
                print("    %-16s %5d rules, %9d places, %+9.0f bits (%+.3f per place); %d rules win" % (
                    nmf, m.sum(), U[a_[m], b_[m]].sum(), G[a_[m], b_[m]].sum(), G[a_[m], b_[m]].sum() / max(1, U[a_[m], b_[m]].sum()), (G[a_[m], b_[m]] > 0).sum()), flush=True)
        if len(bad) == 0 or r == rounds - 1:
            break
        T.ravel()[bad] = -1
    np.save(sys.argv[2], T)
    counts = np.bincount(train, minlength=len(words)).astype(np.float64)
    nm = R.names(words, kind, counts, C)
    nm = nm + [x + "+" for x in nm]
    print(R.show(T, G, U, nm, top=40))
