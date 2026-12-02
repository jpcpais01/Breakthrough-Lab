"""Folds on trial.

A fold is kept only if it pays in prediction on text the counts have not
seen. The model reads the first half of the text and guesses the second
half twice: once from the plain words alone, once from the plain words
and the folded stack together (the geometric mean of the two guesses).
At every guessed word the gain or loss in bits goes to the rule that
made the nearest folded item in sight. A rule whose total is not above
zero is dropped.

Each round, every pair of neighbours on the stack that is seen often
enough is tried both ways: the left item folds into the right one, or
the right item is taken in by the left one (which gets a mark). The
candidates are tried in a few random batches, so that most of them meet
the text without the others. Then all rules stand trial together, twice,
and the losers go. Later rounds work on the stack the earlier rounds
have made, which is how a fold can build on another.
"""
import time
import numpy as np
import rules as RL
import chain as CH
import fold as F


class Trial:
    def __init__(self, ks, is_end, C, gmap, step=5, trust=0.5, bits=25, log=print):
        self.ks = np.asarray(ks, dtype=np.int32)
        self.n = len(ks)
        self.cut = self.n // 2
        self.C = C
        self.NI = 2 * C
        self.is_end = is_end
        self.gmap = gmap
        self.step = step
        self.lam = np.array([1.0 - trust, trust])
        self.off, self.gran, self.lens, self.full, self.nlev = CH.stack_specs(F.TWO)
        self.base = F.Tables(bits)
        self.work = F.Tables(bits)
        self.base_nk = np.zeros((2, self.lens.shape[1] + 1, 6), dtype=np.int64)
        X = np.zeros((self.n, RL.WIDTH), dtype=np.int16)
        RL.tops(self.ks, np.full((self.NI, self.NI), -1, dtype=np.int32), is_end, self.NI, X)
        b = self.base
        F.count_one(b.keys, b.cnt, b.tot, b.n1, b.n2, b.n3, self.base_nk, self.ks, X, self.off, self.gran, self.lens,
                    self.nlev, gmap, self.full, 0, 0, self.cut)
        self.X = X
        self.W = np.full((self.n, RL.XMAX + 1), -1, dtype=np.int32)

    def run(self, T):
        """Gains at the guessed words, and each rule's total and number of places."""
        RL.tops_who(self.ks, T, self.is_end, self.NI, self.X, self.W)
        b, w = self.base, self.work
        for src, dst in ((b.keys, w.keys), (b.cnt, w.cnt), (b.tot, w.tot), (b.n1, w.n1), (b.n2, w.n2), (b.n3, w.n3)):
            np.copyto(dst, src)
        nk = self.base_nk.copy()
        F.count_one(w.keys, w.cnt, w.tot, w.n1, w.n2, w.n3, nk, self.ks, self.X, self.off, self.gran, self.lens,
                    self.nlev, self.gmap, self.full, 1, 0, self.cut)
        out = np.empty(len(range(self.cut, self.n, self.step)))
        F.gains(w.keys, w.cnt, w.tot, w.n1, w.n2, w.n3, nk, self.ks, self.X, self.off, self.gran, self.lens, self.nlev,
                self.gmap, self.lam, self.C, self.cut, self.n, self.step, out)
        score = np.zeros(self.NI * self.NI)
        used = np.zeros(self.NI * self.NI)
        RL.charge(self.W, out, self.cut, self.n, self.step, 4, score, used)
        return out, score.reshape(self.NI, self.NI), used.reshape(self.NI, self.NI)

    def neighbours(self, T, minpair):
        """Pairs (item below the top, top item) seen at least minpair times and not yet a rule."""
        RL.tops(self.ks, T, self.is_end, self.NI, self.X)
        a = self.X[:, 2].astype(np.int64)
        b = self.X[:, 1].astype(np.int64)
        ok = (a < self.NI) & (b < self.NI)
        cnt = np.bincount(a[ok] * self.NI + b[ok], minlength=self.NI * self.NI).reshape(self.NI, self.NI)
        cand = (cnt >= minpair) & (T < 0)
        cand[self.is_end[:self.NI]] = False
        return np.argwhere(cand), cnt


def learn(ks, is_end, C, gmap, rounds=4, minpair=100, batches=6, step=5, trust=0.5, margin=0.02, seed=0, log=print, T=None):
    """The rule table T[A, B] -> Z (or -1), and what each rule earned."""
    t0 = time.time()
    tr = Trial(ks, is_end, C, gmap, step=step, trust=trust, log=log)
    NI = tr.NI
    if T is None:
        T = np.full((NI, NI), -1, dtype=np.int32)
    rng = np.random.RandomState(seed)
    info = []
    score = np.zeros((NI, NI))
    used = np.zeros((NI, NI))
    for r in range(rounds):
        pairs, _ = tr.neighbours(T, minpair)
        if len(pairs) == 0:
            break
        # two ways to fold each pair, in different batches
        first = rng.randint(batches, size=len(pairs))
        second = (first + 1 + rng.randint(batches - 1, size=len(pairs))) % batches
        best = np.full(len(pairs), 0.0)
        bestz = np.full(len(pairs), -1, dtype=np.int32)
        for bt in range(batches):
            Tt = T.copy()
            zs = np.full(len(pairs), -1, dtype=np.int32)
            for i, (a, b) in enumerate(pairs):
                if first[i] == bt:
                    zs[i] = b                                   # the left item folds into the right one
                elif second[i] == bt:
                    zs[i] = a + C if a < C else a               # the left item takes the right one in
            on = zs >= 0
            Tt[pairs[on, 0], pairs[on, 1]] = zs[on]
            out, sc, us = tr.run(Tt)
            s = sc[pairs[on, 0], pairs[on, 1]]
            u = us[pairs[on, 0], pairs[on, 1]]
            good = (s > margin * u) & (s > best[on]) & (u >= 5)
            idx = np.nonzero(on)[0][good]
            best[idx] = s[good]
            bestz[idx] = zs[on][good]
            log("  round %d, batch %d: %d folds tried, %d pay; mean gain %.4f bits per word; %.0f s" % (
                r + 1, bt + 1, int(on.sum()), int(good.sum()), out.mean(), time.time() - t0))
        won = bestz >= 0
        T[pairs[won, 0], pairs[won, 1]] = bestz[won]
        for p in range(2):                                      # all rules together; the losers go
            out, score, used = tr.run(T)
            live = T >= 0
            bad = live & (score <= 0)
            T[bad] = -1
            log("  round %d, all together: %d rules, gain %.4f bits per word, %d lose and go; %.0f s" % (
                r + 1, int(live.sum()), out.mean(), int(bad.sum()), time.time() - t0))
        info.append({"round": r + 1, "pairs": int(len(pairs)), "won": int(won.sum()), "rules": int((T >= 0).sum()), "gain": float(out.mean())})
    out, score, used = tr.run(T)
    log("  folds earned: %d rules, gain %.4f bits per word on the unseen half; %.0f s" % (int((T >= 0).sum()), out.mean(), time.time() - t0))
    return T, score, used, info
