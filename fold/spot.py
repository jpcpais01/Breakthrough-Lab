"""The spotter: one layer of weights on top of the counter, for what a far word decides.

The counter says  P(word) = P(kind | four kinds before) x P(word | kind, four exact words before).
The spotter re-weighs the second part, for the T most frequent words of the kind:

    P(word | kind, sentence so far) = counter's share x exp(sum of weights), rescaled to sum to one

One row of T weights per thing seen in the sentence so far (hashed together with the kind being
chosen from): each kind and each exact word at each of the D places before, each kind and each word
anywhere earlier in the sentence, and a bias. With all weights zero it is the counter. The weights
are learned in one pass over the text the counter counted: at each word, raise the real word and
lower the others by the share the model gave them. One layer, no attention.

    python spot.py                     # 399 kinds on 9.8M words: learn, held-out bits, open half
Rules and line: DEVLOG.md, "The target João set at 20:17, and the spotter".
"""
import os, sys, time, math, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D_, fold as F                       # noqa: E402
import kn                                          # noqa: E402

ORDER = kn.ORDER
M1, M2, S33 = kn.M1, kn.M2, kn.S33
ZERO, ONE = np.uint64(0), np.uint64(1)
MAXH = 24                                          # how far back "anywhere earlier" reaches
MAXF = 4 + 2 * 16 + 2 * MAXH


@njit(cache=True, nogil=True)
def row_of(typ, d, x, k, mask):
    h = (np.uint64(typ * 64 + d) + M1) * M2
    h ^= h >> S33
    h = (h ^ (np.uint64(x) + M1)) * M2
    h ^= h >> S33
    h = (h ^ (np.uint64(k) + M1)) * M2
    h ^= h >> S33
    return np.int64(h & mask)


@njit(cache=True, nogil=True)
def features(sym, ks, s, i, k, D, mask, rows, see):
    """Rows of what is seen before position i in a sentence that began at s.
    see: 1 = kinds by place, 2 = words by place, 4 = kinds anywhere, 8 = words anywhere."""
    n = 0
    rows[n] = row_of(0, 0, 0, k, mask)
    n += 1
    for d in range(1, D + 1):
        j = i - d
        if j < s:
            rows[n] = row_of(1, d, 0, k, mask)             # the sentence began d places back
            n += 1
            break
        if see & 1:
            rows[n] = row_of(2, d, ks[j], k, mask)
            n += 1
        if see & 2:
            rows[n] = row_of(3, d, sym[j], k, mask)
            n += 1
    lo = max(s, i - MAXH)
    for j in range(lo, i):
        dk = False
        dw = False
        for j2 in range(lo, j):
            if ks[j2] == ks[j]:
                dk = True
            if sym[j2] == sym[j]:
                dw = True
        if (see & 4) and not dk:
            rows[n] = row_of(4, 0, ks[j], k, mask)
            n += 1
        if (see & 8) and not dw:
            rows[n] = row_of(5, 0, sym[j], k, mask)
            n += 1
    return n


@njit(cache=True, nogil=True)
def loo_chain(keys, cnt, sym, i, lo, cold, aff):
    """What taking this one sighting of the word at i out of the counts would change: cold[n] = the
    count of its run of n words, aff[n] = whether that count would drop (the longest always; a
    shorter one only if the run above it was seen just this once). The reverse of kn.update."""
    for n in range(ORDER + 1):
        cold[n] = 0
        aff[n] = False
    a = True
    for n in range(min(ORDER, i - lo + 1), 0, -1):
        slot = kn.find(keys, kn.gram_key(sym, i, n))
        c = cnt[slot] if keys[slot] != ZERO else 0
        cold[n] = c
        aff[n] = a
        a = a and c == 1


@njit(cache=True, nogil=True)
def top_probs(keys, cnt, tot, n1, n2, n3, nk, sym, i, lo, cand, nc, vocab, out, wtrue, cold, aff):
    """kn.prob of each of cand[:nc] after the words before position i (the same numbers, the
    contexts looked up once). With wtrue >= 0 the sighting of wtrue at i is left out of the
    counts first (see loo_chain), so the text can be scored as if it had not been counted."""
    t0 = nk[0, 0]
    b1, b2, b3 = nk[0, 1], nk[0, 2], nk[0, 3]
    if wtrue >= 0 and aff[1]:
        t0 -= 1
        if cold[1] == 1:
            b1 -= 1
        elif cold[1] == 2:
            b2 -= 1
            b1 += 1
        elif cold[1] == 3:
            b3 -= 1
            b2 += 1
    if t0 > 0:
        d1, d2, d3 = kn._discounts(nk, 1)
        gamma = d1 * b1 + d2 * b2 + d3 * b3
        for t in range(nc):
            key = (np.uint64(1) * M2)
            key = (key ^ (np.uint64(cand[t]) + M1)) * M2
            key ^= key >> S33
            if key == ZERO:
                key = ONE
            slot = kn.find(keys, key)
            c = cnt[slot] if keys[slot] == key else 0
            if aff[1] and cand[t] == wtrue:
                c -= 1
            disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
            out[t] = (max(c - disc, 0.0) + gamma / vocab) / t0
    else:
        for t in range(nc):
            out[t] = 1.0 / vocab
    hist = min(ORDER - 1, i - lo)
    for n in range(2, hist + 2):
        ckey = kn.gram_key(sym, i - 1, n - 1)
        cslot = kn.find(keys, ckey)
        if keys[cslot] != ckey or tot[cslot] == 0:
            break
        tt = tot[cslot]
        a1, a2, a3 = n1[cslot], n2[cslot], n3[cslot]
        loo = wtrue >= 0 and aff[n]
        if loo:
            tt -= 1
            if cold[n] == 1:
                a1 -= 1
            elif cold[n] == 2:
                a2 -= 1
                a1 += 1
            elif cold[n] == 3:
                a3 -= 1
                a2 += 1
            if tt <= 0:
                break
        hp = np.uint64(n) * M2
        for q in range(i - n + 1, i):
            hp = (hp ^ (np.uint64(sym[q]) + M1)) * M2
            hp ^= hp >> S33
        d1, d2, d3 = kn._discounts(nk, n)
        gamma = d1 * a1 + d2 * a2 + d3 * a3
        for t in range(nc):
            h = (hp ^ (np.uint64(cand[t]) + M1)) * M2
            h ^= h >> S33
            if h == ZERO:
                h = ONE
            slot = kn.find(keys, h)
            c = cnt[slot] if keys[slot] == h else 0
            if loo and cand[t] == wtrue:
                c -= 1
            disc = 0.0 if c == 0 else (d1 if c == 1 else (d2 if c == 2 else d3))
            out[t] = (max(c - disc, 0.0) + gamma * out[t]) / tt


@njit(cache=True, nogil=True)
def kind_mass_loo(keys, cnt, tot, n1, n2, n3, nk, gkeys, gsum, g1, g2, g3, usum, sym, i, lo, k, base, cold, aff):
    """fold.kind_mass for the kind of the word at i, with this sighting of that word left out."""
    p = base
    t0 = nk[0, 0]
    b1, b2, b3 = nk[0, 1], nk[0, 2], nk[0, 3]
    u0, u1, u2, u3 = usum[k, 0], usum[k, 1], usum[k, 2], usum[k, 3]
    if aff[1]:
        t0 -= 1
        u0 -= 1
        if cold[1] == 1:
            b1 -= 1
            u1 -= 1
        elif cold[1] == 2:
            b2 -= 1
            b1 += 1
            u2 -= 1
            u1 += 1
        elif cold[1] == 3:
            b3 -= 1
            b2 += 1
            u3 -= 1
            u2 += 1
    if t0 > 0:
        d1, d2, d3 = kn._discounts(nk, 1)
        gamma = d1 * b1 + d2 * b2 + d3 * b3
        p = (u0 - d1 * u1 - d2 * u2 - d3 * u3 + gamma * p) / t0
    hist = min(ORDER - 1, i - lo)
    for n in range(2, hist + 2):
        ckey = kn.gram_key(sym, i - 1, n - 1)
        cslot = kn.find(keys, ckey)
        if keys[cslot] != ckey or tot[cslot] == 0:
            break
        tt = tot[cslot]
        a1, a2, a3 = n1[cslot], n2[cslot], n3[cslot]
        gk = F.mix(ckey, k)
        gs = kn.find(gkeys, gk)
        s0 = s1 = s2 = s3 = 0
        if gkeys[gs] == gk:
            s0, s1, s2, s3 = gsum[gs], g1[gs], g2[gs], g3[gs]
        if aff[n]:
            tt -= 1
            s0 -= 1
            if cold[n] == 1:
                a1 -= 1
                s1 -= 1
            elif cold[n] == 2:
                a2 -= 1
                a1 += 1
                s2 -= 1
                s1 += 1
            elif cold[n] == 3:
                a3 -= 1
                a2 += 1
                s3 -= 1
                s2 += 1
            if tt <= 0:
                break
        d1, d2, d3 = kn._discounts(nk, n)
        num = s0 - d1 * s1 - d2 * s2 - d3 * s3
        gamma = d1 * a1 + d2 * a2 + d3 * a3
        p = (num + gamma * p) / tt
    return p


@njit(cache=True, nogil=True)
def run(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum, sym, ks, sent, V, tshare,
        top, ntop, slot, Wt, acc, lr, D, see, start, end, step, out, stats, loo):
    """For positions start, start+step, ... < end: the spotter's log2 P(word | kind, sentence so far)
    into out (if out has room), and, if lr > 0, one learning step after each guess. With loo the
    counter's shares leave out the sighting being guessed (for text the counter has counted).
    stats: positions, bits by the counter, bits by the spotter (before its step)."""
    T = top.shape[1]
    mask = np.uint64(Wt.shape[0] - 1)
    pw = np.zeros(T)
    f = np.zeros(T)
    e = np.zeros(T)
    g = np.zeros(T)
    one = np.zeros(1)
    onec = np.zeros(1, dtype=np.int32)
    cold = np.zeros(ORDER + 1, dtype=np.int64)
    aff = np.zeros(ORDER + 1, dtype=np.bool_)
    rows = np.zeros(MAXF, dtype=np.int64)
    keep = out.shape[0] > 0
    for i in range(start, end, step):
        k = ks[i]
        w = sym[i]
        nc = ntop[k]
        wtrue = -1
        if loo:
            loo_chain(wk, wc, sym, i, 0, cold, aff)
            wtrue = w
            pm = kind_mass_loo(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum, sym, i, 0, k, tshare[k], cold, aff)
        else:
            pm = F.kind_mass(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum, sym, i, 0, k, tshare[k])
        top_probs(wk, wc, wt, w1, w2, w3, wnk, sym, i, 0, top[k], nc, V, pw, wtrue, cold, aff)
        nf = features(sym, ks, sent[i], i, k, D, mask, rows, see)
        for t in range(nc):
            f[t] = 0.0
        for r in range(nf):
            row = Wt[rows[r]]
            for t in range(nc):
                f[t] += row[t]
        z = pm
        for t in range(nc):
            x = min(max(f[t], -30.0), 30.0)
            e[t] = pw[t] * math.exp(x)
            z += e[t] - pw[t]
        y = slot[w] if w < slot.shape[0] else -1
        if y >= 0:
            mine = pw[y]
            new = e[y]
        else:
            onec[0] = w
            top_probs(wk, wc, wt, w1, w2, w3, wnk, sym, i, 0, onec, 1, V, one, wtrue, cold, aff)
            mine = one[0]
            new = mine
        before = min(1.0, mine / pm)
        after = min(1.0, new / z)
        stats[0] += 1
        stats[1] -= math.log2(max(before, 1e-300))
        stats[2] -= math.log2(max(after, 1e-300))
        if keep:
            out[(i - start) // step] = math.log2(max(after, 1e-300))
        if lr > 0.0:
            gg = 0.0
            for t in range(nc):
                g[t] = e[t] / z - (1.0 if t == y else 0.0)
                gg += g[t] * g[t]
            if gg > 1e-12:
                for r in range(nf):
                    a = acc[rows[r]] + gg
                    acc[rows[r]] = a
                    sc = lr / math.sqrt(a)
                    row = Wt[rows[r]]
                    for t in range(nc):
                        row[t] -= sc * g[t]


def sentence_starts(sym, is_end, line_starts=None):
    """For every position, where its sentence began (after the last . ? ! or line start)."""
    n = len(sym)
    cut = np.zeros(n + 1, dtype=bool)
    cut[0] = True
    cut[1:][is_end[sym]] = True
    if line_starts is not None:
        cut[line_starts[line_starts <= n]] = True
    idx = np.where(cut[:n], np.arange(n), 0)
    return np.maximum.accumulate(idx)


class Spotter:
    def __init__(self, model, T=64, D=8, bits=22, see=15, minc=5):
        self.m = model
        self.D, self.see = D, see
        C = model.C
        self.top = np.zeros((C, T), dtype=np.int32)
        self.ntop = np.zeros(C, dtype=np.int32)
        self.slot = np.full(model.V, -1, dtype=np.int32)
        kind = model.kind
        for w in range(model.V):                               # ids come in order of falling frequency
            if model.counts[w] < minc:
                break
            k = kind[w]
            if self.ntop[k] < T:
                self.slot[w] = self.ntop[k]
                self.top[k, self.ntop[k]] = w
                self.ntop[k] += 1
        self.W = np.zeros((1 << bits, T), dtype=np.float32)
        self.acc = np.zeros(1 << bits, dtype=np.float32)
        self.is_end = np.zeros(model.V, dtype=bool)
        for p in (".", "?", "!"):
            self.is_end[model.wid[p]] = True
        self.seconds = 0.0

    def _args(self, sym, ks, sent):
        m = self.m
        return (*m.W.t(), *m.G(), sym, ks, sent, m.V, m.tshare, self.top, self.ntop, self.slot, self.W, self.acc)

    def learn(self, train, line_starts, lr=0.1, step=1, threads=4, start=0, end=None):
        """One pass. Returns (positions, counter's bits, spotter's bits as it went) for the word inside its kind."""
        t0 = time.process_time()
        train = np.asarray(train, dtype=np.int32)
        ks = self.m.kind[train].astype(np.int32)
        sent = sentence_starts(train, self.is_end, line_starts)
        end = len(train) if end is None else end
        cuts = np.linspace(max(start, 1), end, threads + 1).astype(np.int64)
        stats = [np.zeros(3) for _ in range(threads)]
        none = np.zeros(0)
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda j: run(*self._args(train, ks, sent), lr, self.D, self.see, cuts[j], cuts[j + 1], step, none, stats[j], True), range(threads)))
        self.seconds += time.process_time() - t0
        s = np.sum(stats, axis=0)
        return int(s[0]), s[1] / s[0], s[2] / s[0]

    def within(self, sym, sent):
        """log2 P(word | kind, sentence so far) for sym[1:]."""
        sym = np.asarray(sym, dtype=np.int32)
        ks = self.m.kind[sym].astype(np.int32)
        out = np.empty(len(sym) - 1)
        run(*self._args(sym, ks, sent), 0.0, self.D, self.see, 1, len(sym), 1, out, np.zeros(3), False)
        return out

    def score_ids(self, sym, sent=None):
        sym = np.asarray(sym, dtype=np.int32)
        parts = np.empty((len(sym) - 1, 2))
        self.m.score_ids(sym, parts)
        if sent is None:
            sent = np.ones(len(sym), dtype=np.int64)            # one sentence after the first token
        return parts[:, 0] + self.within(sym, sent)

    def score_words(self, toks):
        return self.score_ids(self.m.ids(toks))

    def held_logs(self, held, chunk=50_000):
        held = np.asarray(held, dtype=np.int32)
        is_end = self.is_end
        sent_all = sentence_starts(held, is_end)
        out = []
        for s in range(0, len(held) - 1, chunk):
            a = max(0, s - 64)
            seg = held[a:s + chunk + 1]
            lp = self.score_ids(seg, np.maximum(sent_all[a:s + chunk + 1] - a, 0))
            skip = len(seg) - 1 - min(chunk, len(held) - 1 - s)
            out.append(lp[skip:])
        return np.concatenate(out)


def exam(sp, half="dev"):
    fam = {}
    for name, pairs in D_.blimp_pairs(half).items():
        fam[name] = float(np.mean([sp.score_words(["."] + g).sum() > sp.score_words(["."] + b).sum() for g, b in pairs]))
    return float(np.mean(list(fam.values()))), fam


WATCH = ("only_npi_licensor_present", "anaphor_number_agreement", "anaphor_gender_agreement", "npi_present_1", "npi_present_2", "principle_A_c_command")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", type=int, default=400)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--D", type=int, default=8)
    ap.add_argument("--bits", type=int, default=22)
    ap.add_argument("--see", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--exam", type=int, default=1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    fsym, starts, words = D_.full_stream()
    train, held = D_.split(fsym, starts)
    t0 = time.process_time()
    model = F.Fold(train, words, C=a.kinds, rules=None, log=lambda *x: None)
    t_count = time.process_time() - t0
    sp = Spotter(model, T=a.T, D=a.D, bits=a.bits, see=a.see)
    print("counter: %d kinds, %.0f s of processor time | spotter may re-weigh %d words (%.1f%% of the text)" % (
        model.C, t_count, int((sp.slot >= 0).sum()), 100.0 * model.counts[:model.V][sp.slot >= 0].sum() / model.counts.sum()), flush=True)
    res = {"args": vars(a), "kinds": model.C, "count_seconds": t_count, "passes": []}
    for p in range(a.passes):
        n, b0, b1 = sp.learn(train, starts, lr=a.lr, step=a.step)
        print("pass %d: %d words, word inside its kind %.4f bits by the counter, %.4f by the spotter as it learned | %.0f s of processor time so far" % (
            p + 1, n, b0, b1, sp.seconds), flush=True)
        res["passes"].append([n, b0, b1, sp.seconds])
    import tests.many as M_
    base = M_.held_logs(model, held)
    mine = sp.held_logs(held)
    print("held-out text: %.4f bits per word by the counter, %.4f with the spotter" % (-base.mean(), -mine.mean()), flush=True)
    res["held"] = [float(-base.mean()), float(-mine.mean())]
    if a.exam:
        b_mean = F.blimp(model, "dev")
        s_mean, fam = exam(sp)
        print("open half: %.2f by the counter, %.2f with the spotter (%+.2f)" % (100 * b_mean["MEAN"], 100 * s_mean, 100 * (s_mean - b_mean["MEAN"])), flush=True)
        for f in WATCH:
            print("   %-32s %.1f -> %.1f" % (f, 100 * b_mean[f], 100 * fam[f]))
        moved = sorted(((100 * (fam[f] - b_mean[f]), f) for f in fam))
        print("   most lost: " + ", ".join("%s %+.1f" % (f, d) for d, f in moved[:5]))
        print("   most gained: " + ", ".join("%s %+.1f" % (f, d) for d, f in moved[-8:]))
        res["open_half"] = [100 * b_mean["MEAN"], 100 * s_mean]
        res["families"] = {f: [100 * b_mean[f], 100 * fam[f]] for f in fam}
    json.dump(res, open(os.path.join(HERE, "runs", "spot_%d%s.json" % (model.C, a.tag)), "w"), indent=1)
    return sp


if __name__ == "__main__":
    main()
