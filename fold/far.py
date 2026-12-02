"""Far words get a vote, by counting. An exploration after the Fold verdict (see DEVLOG.md).

The kinds model guesses the next kind from the last four kinds. Here every kind seen earlier
in the sentence (two or more words back) may correct that guess. For each triple
(far kind f, last kind p, next kind k) and each pair (f, k) the text is asked: how often did
k come, against how often the model expected it? The log of observed / expected, a share of
it per round, is added to a table, and the guess becomes

    P(k) ~ P_kinds(k | last four kinds) * exp( sum over far kinds f of  L[s, f, p, k] + G[s, f, k] )

where s says whether f stood exactly two words back (s = 0) or further (s = 1).

Every round is one pass of counting against the model as it stands (iterative scaling,
Darroch and Ratcliff 1972; far-word features are Rosenfeld's triggers, 1994). No gradients,
no learning rate. The kinds model counts one half of the text and the ratios are taken on
the other half, so that "expected" is an honest guess.

    python far.py --rounds 8 --half dev
"""
import os
import sys
import json
import time
import shutil
import argparse
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D                                  # noqa: E402
import fold as F                                  # noqa: E402
import probe as PR                                # noqa: E402

REACH = 8                                         # a far word is 2 to REACH words back, in the same sentence


@njit(cache=True)
def far_set(ks, i, is_end, reach, buf, slot):
    """The far kinds of word i, inside its sentence: the kind exactly two words back (slot 0),
    and the different kinds 3..reach words back (slot 1). Returns how many."""
    n = 0
    j = i - 1
    if j < 0 or is_end[ks[j]]:
        return 0
    j -= 1
    if j < 0 or is_end[ks[j]]:
        return 0
    buf[0] = ks[j]
    slot[0] = 0
    n = 1
    j -= 1
    while j >= 0 and i - j <= reach and not is_end[ks[j]]:
        f = ks[j]
        dup = False
        for m in range(1, n):
            if buf[m] == f:
                dup = True
                break
        if not dup:
            buf[n] = f
            slot[n] = 1
            n += 1
        j -= 1
    return n


@njit(cache=True)
def base_dists(keys, cnt, tot, n1, n2, n3, nk, X, off, gran, lens, nlev, gmap, lam, C, mode, start, end, step, out):
    """out[j] = the kinds model's guess (all kinds) at word start + j * step."""
    one = np.zeros(C)
    acc = np.zeros(C)
    j = 0
    for i in range(start, end, step):
        F.kind_dist(keys, cnt, tot, n1, n2, n3, nk, X[i], off, gran, lens, nlev, gmap, lam, C, one, acc, mode)
        for c in range(C):
            out[j, c] = acc[c]
        j += 1


@njit(cache=True)
def correct(acc, ks, i, is_end, reach, L, G, pair, buf, slot, q):
    """q = acc corrected by the far kinds of word i. Returns how many far kinds spoke."""
    C = acc.shape[0]
    n = far_set(ks, i, is_end, reach, buf, slot)
    if n == 0:
        for c in range(C):
            q[c] = acc[c]
        return 0
    p = ks[i - 1]
    z = 0.0
    for c in range(C):
        s = 0.0
        for m in range(n):
            s += G[slot[m], buf[m], c]
            if pair:
                s += L[slot[m], buf[m], p, c]
        q[c] = acc[c] * np.exp(s)
        z += q[c]
    for c in range(C):
        q[c] /= z
    return n


@njit(cache=True)
def one_round(base, ks, is_end, reach, start, step, L, G, pair, obs, exp, obs2, exp2):
    """One pass: the model as it stands guesses; observed and expected counts are taken. One place
    in five is only watched; the other four are counted in two separate halves (obs[0], obs[1]),
    so that a cell can be asked whether both halves of the text agree about it.
    Returns bits per kind of the model as it stands (counted places, watched places) and of the
    kinds model alone on the watched places."""
    C = base.shape[1]
    buf = np.zeros(64, dtype=np.int32)
    slot = np.zeros(64, dtype=np.int32)
    q = np.zeros(C)
    acc = np.zeros(C)
    fit = 0.0
    val = 0.0
    val0 = 0.0
    nfit = 0
    nval = 0
    for j in range(base.shape[0]):
        i = start + j * step
        for c in range(C):
            acc[c] = base[j, c]
        k = ks[i]
        n = correct(acc, ks, i, is_end, reach, L, G, pair, buf, slot, q)
        m5 = j % 5
        if m5 == 0:
            val -= np.log2(max(q[k], 1e-30))
            val0 -= np.log2(max(acc[k], 1e-30))
            nval += 1
            continue
        h = 0 if m5 < 3 else 1
        fit -= np.log2(max(q[k], 1e-30))
        nfit += 1
        if n > 0:
            p = ks[i - 1]
            for m in range(n):
                f = buf[m]
                sl = slot[m]
                obs2[h, sl, f, k] += 1.0
                if pair:
                    obs[h, sl, f, p, k] += 1.0
                for c in range(C):
                    exp2[h, sl, f, c] += q[c]
                    if pair:
                        exp[h, sl, f, p, c] += q[c]
    return fit / nfit, val / nval, val0 / nval


@njit(cache=True)
def far_logs(keys, cnt, tot, n1, n2, n3, nk, X, off, gran, lens, nlev, gmap, lam, C, mode,
             ks, is_end, reach, L, G, pair, start, end, step, out):
    """out[j] = log2 P(kind of word start + j * step), with the far kinds' vote."""
    one = np.zeros(C)
    acc = np.zeros(C)
    q = np.zeros(C)
    buf = np.zeros(64, dtype=np.int32)
    slot = np.zeros(64, dtype=np.int32)
    j = 0
    for i in range(start, end, step):
        F.kind_dist(keys, cnt, tot, n1, n2, n3, nk, X[i], off, gran, lens, nlev, gmap, lam, C, one, acc, mode)
        correct(acc, ks, i, is_end, reach, L, G, pair, buf, slot, q)
        out[j] = np.log2(max(q[ks[i]], 1e-30))
        j += 1


class Far:
    """A Fold model whose guess of the next kind is corrected by the far kinds."""

    def __init__(self, model, L, G, pair=True, reach=REACH):
        self.m, self.L, self.G, self.pair, self.reach = model, L, G, pair, reach
        self.ids = model.ids

    def kind_logs(self, sym, step=1):
        m = self.m
        sym = np.asarray(sym, dtype=np.int32)
        ks = m.kind[sym].astype(np.int32)
        out = np.empty(len(range(1, len(sym), step)))
        far_logs(*m.KT(), m.stack(ks), *m.VW(), m.lam, m.C, m.mode, ks, m.is_end, self.reach, self.L, self.G, self.pair,
                 1, len(sym), step, out)
        return out

    def score_ids(self, sym, parts=None):
        if parts is None:
            parts = np.empty((len(sym) - 1, 2))
        self.m.score_ids(sym, parts)
        parts[:, 0] = self.kind_logs(sym)
        return parts.sum(1)

    def score_words(self, toks):
        return self.score_ids(self.ids(toks))


def prepare(train, words, C=400, every=3, log=print):
    """The kinds model counted on the first half of the text, and its guesses at every
    `every`-th word of the second half."""
    t0 = time.time()
    n = len(train)
    half = n // 2
    src = os.path.join(D.DATA, "kinds_%d_%d.npy" % (n, C))          # the half model must use the same kinds
    dst = os.path.join(D.DATA, "kinds_%d_%d.npy" % (half, C))
    if os.path.exists(src) and not os.path.exists(dst):
        shutil.copy(src, dst)
    A = F.Fold(train[:half], words, C=C, rules=None, log=lambda *a: None)
    ks = A.kind[train].astype(np.int32)
    X = A.stack(ks)
    base = np.empty((len(range(half, n, every)), A.C), dtype=np.float32)
    base_dists(*A.KT(), X, *A.VW(), A.lam, A.C, A.mode, half, n, every, base)
    log("  the kinds model's guesses at %d places of the half it did not count; %.0f s" % (len(base), time.time() - t0))
    A.W = None                                             # only the kind tables are needed from here on
    A.gkeys = A.gsum = A.g1 = A.g2 = A.g3 = None
    return A, ks, base, half


def step_of(obs, exp, alpha, sure, agree):
    """How far a cell moves: the log of observed / expected (small counts damped by alpha).
    agree: computed on each half of the counted text apart; a cell moves only if both halves
    point the same way, and then only as far as the less convinced half says."""
    if agree:
        a = np.log((obs[0] + alpha) / (exp[0] + alpha))
        b = np.log((obs[1] + alpha) / (exp[1] + alpha))
        up = np.where(a * b > 0, np.where(np.abs(a) < np.abs(b), a, b), 0.0)
    else:
        o, e = obs[0] + obs[1], exp[0] + exp[1]
        up = np.log((o + alpha) / (e + alpha))
        if sure > 0:
            up[np.abs(o - e) < sure * np.sqrt(e + 1.0)] = 0.0
    return up


def fit(A, ks, base, half, every=3, rounds=12, share=0.25, alpha=5.0, sure=0.0, pair=True, reach=REACH, agree=False,
        log=print, held=None):
    """The tables L[f, p, k] and G[f, k]. Rounds stop when the watched places (one in five, never
    counted) stop being guessed better; the tables of the best round are kept."""
    t0 = time.time()
    Cn = A.C
    L = np.zeros((2, Cn, Cn, Cn) if pair else (2, 1, 1, 1), dtype=np.float32)      # slot 0: two words back; slot 1: further
    G = np.zeros((2, Cn, Cn), dtype=np.float32)
    info = []
    best = (np.inf, L.copy(), G.copy())
    for r in range(rounds + 1):
        obs = np.zeros((2,) + L.shape, dtype=np.float32)
        exp = np.zeros((2,) + L.shape, dtype=np.float32)
        obs2 = np.zeros((2, 2, Cn, Cn))
        exp2 = np.zeros((2, 2, Cn, Cn))
        bf, bv, bv0 = one_round(base, ks, A.is_end, reach, half, every, L, G, pair, obs, exp, obs2, exp2)
        hb = float(-Far(A, L, G, pair, reach).kind_logs(held[:60001]).mean()) if held is not None else float("nan")
        log("  round %d: bits per kind %.4f where counted, %.4f where watched (kinds alone %.4f), held-out %.4f; %.0f s" % (
            r, bf, bv, bv0, hb, time.time() - t0))
        info.append({"round": r, "counted": float(bf), "watched": float(bv), "kinds_alone": float(bv0), "held": hb})
        if bv >= best[0]:
            break
        best = (bv, L.copy(), G.copy())
        G += (share * step_of(obs2, exp2, alpha, sure, agree)).astype(np.float32)
        if pair:
            L += (share * step_of(obs, exp, alpha, sure, agree)).astype(np.float32)
    return best[1], best[2], info


def learn(train, words, C=400, every=3, log=print, held=None, **kw):
    A, ks, base, half = prepare(train, words, C, every, log)
    return fit(A, ks, base, half, every, log=log, held=held, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=int, default=400)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--share", type=float, default=0.25, help="share of log(observed / expected) added per round")
    ap.add_argument("--alpha", type=float, default=5.0, help="counts below this say little")
    ap.add_argument("--sure", type=float, default=0.0, help="a cell moves only if observed and expected differ by this many times what luck gives")
    ap.add_argument("--agree", type=int, default=0, help="1: a cell moves only as far as both halves of the counted text agree")
    ap.add_argument("--pair", type=int, default=1, help="1: far kind with the last kind; 0: far kind alone")
    ap.add_argument("--reach", type=int, default=REACH)
    ap.add_argument("--half", default="dev", choices=("dev", "test", "both", "none"))
    ap.add_argument("--tag", default="far")
    a = ap.parse_args()
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts)
    t0 = time.time()
    L, G, info = learn(train, words, C=a.C, rounds=a.rounds, share=a.share, alpha=a.alpha, sure=a.sure, pair=bool(a.pair), reach=a.reach, agree=bool(a.agree), held=held)
    t_far = time.time() - t0
    np.savez_compressed(os.path.join(D.DATA, "far_%s.npz" % a.tag), L=L, G=G)
    model = F.Fold(train, words, C=a.C, rules=None, log=lambda *a: None)
    far = Far(model, L, G, bool(a.pair), a.reach)
    res = {"tag": a.tag, "args": vars(a), "rounds": info, "seconds_far": t_far}
    h2 = held[len(held) // 2:]
    res["kind_bits_kinds_only"] = float(-model.kind_logs(h2).mean())
    res["kind_bits"] = float(-far.kind_logs(h2).mean())
    res["held_bits_per_word"] = F.held_bits(far, held)
    res["probe"] = PR.run(far, train, words)
    print(PR.line(res["probe"]), flush=True)
    print("held-out text: %.3f bits per word; bits per kind %.4f (kinds alone %.4f); far tables learned in %.0f s" % (
        res["held_bits_per_word"], res["kind_bits"], res["kind_bits_kinds_only"], t_far), flush=True)
    for half in {"dev": ("dev",), "test": ("test",), "both": ("dev", "test"), "none": ()}[a.half]:
        t1 = time.time()
        res["blimp_" + half] = F.blimp(far, half)
        print("BLiMP %s mean %.4f (%.0f s)" % (half, res["blimp_" + half]["MEAN"], time.time() - t1), flush=True)
    json.dump(res, open(os.path.join(HERE, "runs", "far_%s.json" % a.tag), "w"), indent=1)


if __name__ == "__main__":
    main()
