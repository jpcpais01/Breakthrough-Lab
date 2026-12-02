"""The chain of ratios in bits per word: in the stream, with the cache inside the kind, and every sentence read alone.

Same measures as tests/cache_bits.py and tests/alone_bits.py, for comparison with the
transformer's training curve (runs/gpt_main.log). No exam.

    python tests/ratio_bits.py "a,a_pair,w2,w34,wfar" [window ...]
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, ratio as RT
from cache_bits import stream_parts, cache_terms, fit

a, a_pair, w2, w34, wfar = [float(x) for x in sys.argv[1].split(",")]
windows = [int(x) for x in sys.argv[2:]] or [1000]
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
t0 = time.time()
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
t1 = time.time()
v = RT.Ratio(model, train, a, a_pair, w2, w34, wfar)
print("kinds and their counts: %.0f s; the chain's own counting: %.1f s" % (t1 - t0, time.time() - t1), flush=True)
V, C = len(model.kind), model.C
kind = model.kind.astype(np.int32)
grp = model.gmap[2][:C].astype(np.int64)
ends = np.zeros(V, dtype=np.bool_)
for w in (".", "?", "!"):
    ends[model.wid[w]] = True
half = len(held) // 2
for name, m in (("kinds only", model), ("chain of ratios", v)):
    t0 = time.time()
    parts = stream_parts(m, held)
    pw = np.exp2(parts[:, 1])
    g = grp[kind[held[1:]]]
    base = -(parts.sum(1))
    print("%s: %.4f bits per word on the held-out text (%.4f per kind, %.4f inside the kind), %.4f on its second half | %.0f s" % (
        name, base.mean(), -parts[:, 0].mean(), -parts[:, 1].mean(), base[half:].mean(), time.time() - t0), flush=True)
    for alone in (False, True):
        for N in (windows if not alone else [10 ** 9]):
            share = np.zeros(len(held) - 1)
            has = np.zeros(len(held) - 1, dtype=np.bool_)
            cache_terms(held.astype(np.int64), kind, N, V, C, ends, alone, share, has)
            ok = has[:half]
            mu = fit(pw[:half][ok], share[:half][ok], g[:half][ok], 16)
            mix = np.where(has, (1 - mu[g]) * pw + mu[g] * share, pw)
            bits = -(parts[:, 0] + np.log2(np.maximum(mix, 1e-300)))
            print("   + cache of %s: %.4f bits per word on the second half (%.4f on the first, where the 16 numbers were set)" % (
                "the sentence so far" if alone else "the last %d words" % N, bits[half:].mean(), bits[:half].mean()), flush=True)
sents, cur = [], []
endset = set(np.nonzero(ends)[0].tolist())
for i in held.tolist():
    cur.append(i)
    if i in endset:
        sents.append(cur)
        cur = []
for name, m in (("kinds only", model), ("chain of ratios", v)):
    tot, n = 0.0, 0
    for s in sents:
        tot -= float(m.score_words(["."] + [words[i] for i in s]).sum())
        n += len(s)
    print("%s, every sentence read alone: %.4f bits per word" % (name, tot / n), flush=True)
