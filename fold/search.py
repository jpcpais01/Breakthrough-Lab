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
import company as CO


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

    def run(self, T, new=None, base=None):
        """Gains at the guessed words (both readings together against the plain one), and for
        every rule on trial its total, its number of places and its sureness.

        Without `new`, every rule is on trial and is judged against the plain reading. With
        `new` (which rules are on trial) and `base` (the gains of the table they were added
        to), a rule is judged by what it adds to that table: a fold has to beat the model as
        it stands, not the model without any folding."""
        if new is None:
            new = np.ones(self.NI * self.NI, dtype=np.bool_)
        RL.tops_who(self.ks, T, self.is_end, self.NI, self.X, self.W, new.ravel())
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
        sq = np.zeros(self.NI * self.NI)
        RL.charge(self.W, out if base is None else out - base, self.cut, self.n, self.step, 4, score, used, sq)
        sure = score / np.sqrt(sq + 1e-9)
        sh = (self.NI, self.NI)
        return out, score.reshape(sh), used.reshape(sh), sure.reshape(sh)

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


def learn(ks, is_end, C, gmap, rounds=4, minpair=100, batches=4, step=5, trust=0.5, margin=0.02, sure=2.0, seed=0,
          log=print, T=None, on_round=None):
    """The rule table T[A, B] -> Z (or -1), and what each rule earned.

    A fold on trial is kept if, where it made the nearest new item in sight, the model with
    it beats the model without it by more than `margin` bits per place, and steadily so
    (its total is more than `sure` times the size luck alone would give)."""
    t0 = time.time()
    tr = Trial(ks, is_end, C, gmap, step=step, trust=trust, log=log)
    NI = tr.NI
    if T is None:
        T = np.full((NI, NI), -1, dtype=np.int32)
        base = np.zeros(len(range(tr.cut, tr.n, step)))
    else:
        T = T.copy()
        base = tr.run(T)[0]
    rng = np.random.RandomState(seed)
    info = []
    score = np.zeros((NI, NI))
    used = np.zeros((NI, NI))
    log("  start: %d rules, gain %.4f bits per word" % (int((T >= 0).sum()), base.mean()))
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
            new = np.zeros((NI, NI), dtype=np.bool_)
            new[pairs[on, 0], pairs[on, 1]] = True
            out, sc, us, su = tr.run(Tt, new, base)
            s = sc[pairs[on, 0], pairs[on, 1]]
            u = us[pairs[on, 0], pairs[on, 1]]
            z = su[pairs[on, 0], pairs[on, 1]]
            good = (s > margin * u) & (z > sure) & (s > best[on])
            idx = np.nonzero(on)[0][good]
            best[idx] = s[good]
            bestz[idx] = zs[on][good]
            log("  round %d, batch %d: %d folds tried, %d pay; gain %.4f bits per word; %.0f s" % (
                r + 1, bt + 1, int(on.sum()), int(good.sum()), out.mean(), time.time() - t0))
        won = bestz >= 0
        Tn = T.copy()
        Tn[pairs[won, 0], pairs[won, 1]] = bestz[won]
        new = np.zeros((NI, NI), dtype=np.bool_)
        new[pairs[won, 0], pairs[won, 1]] = True
        for p in range(3):                                      # the winners together; the losers go
            out, sc, us, su = tr.run(Tn, new, base)
            bad = new & ((sc <= margin * us) | (su <= sure))
            log("  round %d, winners together: %d new folds, gain %.4f bits per word, %d lose and go; %.0f s" % (
                r + 1, int(new.sum()), out.mean(), int(bad.sum()), time.time() - t0))
            score[new] = sc[new]
            used[new] = us[new]
            if not bad.any():
                break
            Tn[bad] = -1
            new &= ~bad
        else:
            out = tr.run(Tn)[0]
        if out.mean() <= base.mean():
            log("  round %d adds nothing (%.4f against %.4f): stop" % (r + 1, out.mean(), base.mean()))
            break
        T, base = Tn, out
        info.append({"round": r + 1, "pairs": int(len(pairs)), "won": int(new.sum()), "rules": int((T >= 0).sum()), "gain": float(base.mean())})
        log("  after round %d: %d rules, gain %.4f bits per word on the unseen half; %.0f s" % (
            r + 1, int((T >= 0).sum()), base.mean(), time.time() - t0))
        if on_round is not None:
            on_round(r + 1, T)
    return T, score, used, info


def learn_company(ks, is_end, C, gmap, rounds=6, minpair=100, side=2.0, batches=0, step=5, trust=0.5, margin=0.02,
                  sure=2.0, seed=0, log=print, T=None, on_round=None, names=None,
                  keep="harmless", own_first=True, fair=False):
    """Folds proposed by company, kept by prediction.

    Each round, every pair of neighbours on the stack that is seen often enough is compared
    with every kind: does the pair keep the company of that kind, on its left and on its
    right (company.py)? If some kind is within `side` bits on both sides, the nearest one is
    proposed: the pair folds into that kind. The proposals then stand trial as in learn():
    with keep="pays" a fold is kept only if the model with it predicts unseen text better
    than the model without it; with keep="harmless" it is kept unless the model with it
    predicts surely worse (company proposes, prediction can only say no)."""
    t0 = time.time()
    tr = Trial(ks, is_end, C, gmap, step=step, trust=trust, log=log)
    NI = tr.NI
    if T is None:
        T = np.full((NI, NI), -1, dtype=np.int32)
        base = np.zeros(len(range(tr.cut, tr.n, step)))
    else:
        T = T.copy()
        base = tr.run(T)[0]
    rng = np.random.RandomState(seed)
    info = []
    score = np.zeros((NI, NI))
    used = np.zeros((NI, NI))
    for r in range(rounds):
        RL.tops(tr.ks, T, is_end, NI, tr.X)
        pairs, cnt, D, DL, DR = CO.company(tr.ks, tr.X, C, T, is_end, minpair, fair=fair)
        D = np.where((DL <= side) & (DR <= side), D, np.inf)
        zs = np.argmin(D, axis=1).astype(np.int32)
        if own_first:
            # a pair that keeps the company of one of its own two items folds into that item
            # (the phrase is a kind of its head); only otherwise into the nearest other kind
            ar = np.arange(len(pairs))
            a, b = pairs[:, 0], pairs[:, 1]
            da = np.where(a < C, D[ar, np.minimum(a, C - 1)], np.inf)
            db = np.where(b < C, D[ar, np.minimum(b, C - 1)], np.inf)
            own = np.where(da <= db, a, b).astype(np.int32)
            zs = np.where(np.isfinite(np.minimum(da, db)), own, zs).astype(np.int32)
        has = np.isfinite(D[np.arange(len(pairs)), zs])
        log("  round %d: %d pairs seen %d times or more, %d keep the company of some kind; %.0f s" % (
            r + 1, len(pairs), minpair, int(has.sum()), time.time() - t0))
        pairs, zs, cnt = pairs[has], zs[has], cnt[has]
        if len(pairs) == 0:
            break
        if names is not None:
            for i in np.argsort(-cnt)[:25]:
                log("      %7d  [%s] [%s] -> [%s]" % (cnt[i], names[pairs[i, 0]], names[pairs[i, 1]], names[zs[i]]))
        which = rng.randint(max(batches, 1), size=len(pairs))
        won = np.zeros(len(pairs), dtype=np.bool_) if batches > 0 else np.ones(len(pairs), dtype=np.bool_)
        for bt in range(batches):
            on = which == bt
            Tt = T.copy()
            Tt[pairs[on, 0], pairs[on, 1]] = zs[on]
            new = np.zeros((NI, NI), dtype=np.bool_)
            new[pairs[on, 0], pairs[on, 1]] = True
            out, sc, us, su = tr.run(Tt, new, base)
            s = sc[pairs[on, 0], pairs[on, 1]]
            u = us[pairs[on, 0], pairs[on, 1]]
            z = su[pairs[on, 0], pairs[on, 1]]
            good = ((s > margin * u) & (z > sure)) if keep == "pays" else ~((s < 0) & (z < -sure))
            won[np.nonzero(on)[0][good]] = True
            log("  round %d, batch %d: %d folds tried, %d pay; gain %.4f bits per word; %.0f s" % (
                r + 1, bt + 1, int(on.sum()), int(good.sum()), out.mean(), time.time() - t0))
        Tn = T.copy()
        Tn[pairs[won, 0], pairs[won, 1]] = zs[won]
        new = np.zeros((NI, NI), dtype=np.bool_)
        new[pairs[won, 0], pairs[won, 1]] = True
        for p in range(3):                                      # the winners together; the losers go
            out, sc, us, su = tr.run(Tn, new, base)
            bad = new & (((sc <= margin * us) | (su <= sure)) if keep == "pays" else ((sc < 0) & (su < -sure)))
            log("  round %d, winners together: %d new folds, gain %.4f bits per word, %d lose and go; %.0f s" % (
                r + 1, int(new.sum()), out.mean(), int(bad.sum()), time.time() - t0))
            score[new] = sc[new]
            used[new] = us[new]
            if not bad.any():
                break
            Tn[bad] = -1
            new &= ~bad
        else:
            out = tr.run(Tn)[0]
        if out.mean() <= base.mean() or not new.any():
            log("  round %d adds nothing (%.4f against %.4f): stop" % (r + 1, out.mean(), base.mean()))
            break
        T, base = Tn, out
        info.append({"round": r + 1, "pairs": int(len(pairs)), "won": int(new.sum()), "rules": int((T >= 0).sum()), "gain": float(base.mean())})
        log("  after round %d: %d rules, gain %.4f bits per word on the unseen half; %.0f s" % (
            r + 1, int((T >= 0).sum()), base.mean(), time.time() - t0))
        if on_round is not None:
            on_round(r + 1, T)
    return T, score, used, info
