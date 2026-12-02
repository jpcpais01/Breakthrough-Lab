"""How far does counting get on prediction when it may look back as far as the transformer?

A cache inside the kind (Kuhn and De Mori 1990, applied to the word-inside-the-kind part):
the kind of the next word is guessed as before; inside the kind, a word that was said in the
last N words gets a share of the guess,

    P(w | kind, past) = (1 - m) * P(w | kind, last 4 words) + m * (times w was said / times its kind was said)

where m is one number per coarse group of kinds (16 numbers), set on the first half of the
held-out text by counting who was right (EM), and judged on the second half. No exam.

    python tests/cache_bits.py [window ...]
"""
import sys, os, time, numpy as np
from numba import njit
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, product as P


def stream_parts(m, seq, chunk=50_000):
    """log2 of (kind part, word part) for every word of seq after the first, with the words before in sight."""
    out = np.zeros((len(seq) - 1, 2))
    for s in range(0, len(seq) - 1, chunk):
        seg = seq[max(0, s - 64):s + chunk + 1]
        p = np.empty((len(seg) - 1, 2))
        m.score_ids(seg, p)
        skip = len(seg) - 1 - min(chunk, len(seq) - 1 - s)
        out[s:s + len(p) - skip] = p[skip:]
    return out


@njit(cache=True)
def cache_terms(seq, kind, N, V, C, ends, alone, share, has):
    """share[i - 1] = (times word i was said in the last N words) / (times its kind was said);
    has[i - 1] = its kind was said at all. alone: the cache is emptied at every sentence end."""
    cw = np.zeros(V, dtype=np.int32)
    ck = np.zeros(C, dtype=np.int32)
    start = 0
    for i in range(1, len(seq)):
        j = i - 1
        cw[seq[j]] += 1
        ck[kind[seq[j]]] += 1
        if alone and ends[seq[j]]:
            for t in range(start, i):
                cw[seq[t]] -= 1
                ck[kind[seq[t]]] -= 1
            start = i
        elif i - start > N:
            cw[seq[start]] -= 1
            ck[kind[seq[start]]] -= 1
            start += 1
        w = seq[i]
        k = kind[w]
        has[i - 1] = ck[k] > 0
        share[i - 1] = cw[w] / ck[k] if ck[k] > 0 else 0.0


def fit(p, c, g, G, rounds=30):
    """One mixing number per group, by EM: the share of the places where the cache was the one that was right."""
    mu = np.full(G, 0.1)
    for _ in range(rounds):
        post = mu[g] * c / np.maximum((1 - mu[g]) * p + mu[g] * c, 1e-300)
        num = np.bincount(g, weights=post, minlength=G)
        den = np.bincount(g, minlength=G)
        mu = np.clip(num / np.maximum(den, 1), 1e-4, 0.95)
    return mu


if __name__ == "__main__":
    windows = [int(x) for x in sys.argv[1:]] or [50, 200, 1000]
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts)
    model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
    prod = P.Product(model, train, 2.0, 0.4, 8, 2, 2, 0.3)
    V, C = len(model.kind), model.C
    kind = model.kind.astype(np.int32)
    grp = model.gmap[2][:C].astype(np.int64)
    ends = np.zeros(V, dtype=np.bool_)
    for w in (".", "?", "!"):
        ends[model.wid[w]] = True
    half = len(held) // 2
    for name, m in (("kinds only", model), ("product back-off", prod)):
        parts = stream_parts(m, held)
        pk, pw = np.exp2(parts[:, 0]), np.exp2(parts[:, 1])
        g = grp[kind[held[1:]]]
        base = -(parts.sum(1))
        print("%s: %.4f bits per word on the held-out text, %.4f on its second half" % (name, base.mean(), base[half:].mean()), flush=True)
        for alone in (False, True):
            for N in (windows if not alone else [10 ** 9]):
                share = np.zeros(len(held) - 1)
                has = np.zeros(len(held) - 1, dtype=np.bool_)
                cache_terms(held.astype(np.int64), kind, N, V, C, ends, alone, share, has)
                a = has[:half]
                mu = fit(pw[:half][a], share[:half][a], g[:half][a], 16)
                mix = np.where(has, (1 - mu[g]) * pw + mu[g] * share, pw)
                bits = -(parts[:, 0] + np.log2(np.maximum(mix, 1e-300)))
                print("   + cache of %s: %.4f bits per word on the second half (%.4f on the first, where the 16 numbers were set); repeats: %.1f%% of words" % (
                    "the sentence so far" if alone else "the last %d words" % N, bits[half:].mean(), bits[:half].mean(), 100 * (share > 0).mean()), flush=True)
                if N == windows[-1] or alone:
                    print("     mixing numbers by group: " + " ".join("%.2f" % x for x in mu))
