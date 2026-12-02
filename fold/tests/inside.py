"""The word inside its kind, guessed from the KINDS before as well as from the exact words before.

    python tests/inside.py            # 9.8M words, 399 kinds; prints held-out bits and the open half of the exam

P(word | kind, kinds of the 3 words before), falling back to 2, 1, 0 kinds:
    P_n = (count(context, word) + m * P_(n-1)) / (count(context, kind) + m)
mixed with the exact-word guess: share * kinds guess + (1 - share) * exact guess.
m and the share are picked on held-out text. Rules and line: DEVLOG.md, "A hole in the counter".
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F

C_ASK = int(os.environ.get("INSIDE_C", "400"))
WORDS = os.environ.get("INSIDE_WORDS")
t0 = time.time()
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts, int(WORDS) if WORDS else None)
model = F.Fold(train, words, C=C_ASK, rules=None, log=lambda *a: None)
C = model.C
V0 = len(words)
print("model ready, %d words, %d kinds, %.0f s" % (len(train), C, time.time() - t0), flush=True)

# ---- counts of (kinds before, word) and (kinds before, kind)
kt = model.kind[train].astype(np.int64)
wt = train.astype(np.int64)
B = C + 1                                   # one more "kind": nothing before
c1 = np.bincount(train, minlength=V0).astype(np.float64)
ck = np.bincount(kt, weights=None, minlength=C).astype(np.float64)


def table(keys):
    u, c = np.unique(keys, return_counts=True)
    return u, c.astype(np.float64)


def look(tab, keys):
    u, c = tab
    j = np.searchsorted(u, keys)
    j[j >= len(u)] = 0
    return np.where(u[j] == keys, c[j], 0.0)


def ctx(k1, k2, k3, order):
    x = np.zeros_like(k1)
    if order >= 3:
        x = x * B + k3
    if order >= 2:
        x = x * B + k2
    if order >= 1:
        x = x * B + k1
    return x


n = len(train)
k1 = np.full(n, C, dtype=np.int64); k1[1:] = kt[:-1]
k2 = np.full(n, C, dtype=np.int64); k2[2:] = kt[:-2]
k3 = np.full(n, C, dtype=np.int64); k3[3:] = kt[:-3]
NUM, DEN = {}, {}
for order in (1, 2, 3):
    x = ctx(k1, k2, k3, order)
    NUM[order] = table(x * V0 + wt)
    DEN[order] = table(x * C + kt)
    print("order %d: %d (context, word) entries" % (order, len(NUM[order][0])), flush=True)
del k1, k2, k3


def inside_kinds(sym, ks, m):
    """log2 P(word | kind, kinds before) for sym[1:], given the words from sym[0] on. NaN where the word was never seen."""
    sym = np.asarray(sym, dtype=np.int64); ks = np.asarray(ks, dtype=np.int64)
    L = len(sym)
    a1 = np.full(L, C, dtype=np.int64); a1[1:] = ks[:-1]
    a2 = np.full(L, C, dtype=np.int64); a2[2:] = ks[:-2]
    a3 = np.full(L, C, dtype=np.int64); a3[3:] = ks[:-3]
    seen = sym < V0
    w = np.where(seen, sym, 0)
    cw = np.where(seen, c1[w], 0.0)
    p = cw / ck[ks]
    for order in (1, 2, 3):
        x = ctx(a1, a2, a3, order)
        num = np.where(seen, look(NUM[order], x * V0 + w), 0.0)
        den = look(DEN[order], x * C + ks)
        p = (num + m * p) / (den + m)
    out = np.log2(np.maximum(p, 1e-300))
    out[cw == 0] = np.nan
    return out[1:]


def mixed(lw, lk2, share):
    """log2 of share * kinds guess + (1 - share) * exact guess; the exact guess alone where the word was never seen."""
    out = np.log2(share * np.exp2(np.nan_to_num(lk2, nan=-1e9)) + (1 - share) * np.exp2(lw))
    return np.where(np.isnan(lk2), lw, out)


# ---- held-out text: pick m and the share
HN = int(os.environ.get("INSIDE_HELD", "300000"))
hk, hw, hi = [], [], {1: [], 3: [], 10: [], 30: []}
for s in range(0, min(HN, len(held) - 1), 50_000):
    seg = held[max(0, s - 64):s + 50_000 + 1]
    parts = np.empty((len(seg) - 1, 2))
    model.score_ids(seg, parts)
    skip = len(seg) - 1 - min(50_000, len(held) - 1 - s)
    hk.append(parts[skip:, 0]); hw.append(parts[skip:, 1])
    ks = model.kind[seg]
    for m in hi:
        hi[m].append(inside_kinds(seg, ks, m)[skip:])
hk = np.concatenate(hk); hw = np.concatenate(hw)
base_bits = -(hk + hw).mean()
print("held-out, %d words: %.4f bits per word as it is (kind %.4f, word inside %.4f)" % (len(hk), base_bits, -hk.mean(), -hw.mean()), flush=True)
best = (base_bits, None, 0.0)
for m in hi:
    lk2 = np.concatenate(hi[m])
    line = "  m %-3d kinds guess alone %.4f |" % (m, -(hk + np.where(np.isnan(lk2), hw, lk2)).mean())
    for share in (0.1, 0.2, 0.3, 0.5, 0.7):
        b = -(hk + mixed(hw, lk2, share)).mean()
        line += " share %.1f: %.4f" % (share, b)
        if b < best[0]:
            best = (b, m, share)
    print(line, flush=True)
print("picked on held-out text: m %s, share %.1f, %.4f bits per word (as it is: %.4f)" % (best[1], best[2], best[0], base_bits), flush=True)
M, SHARE = best[1] or 3, best[2] or 0.3

# ---- the open half of the exam
t1 = time.time()
rows = []
tot = {"as it is": 0, "mixed": 0, "kinds guess only": 0, "no word part": 0, "half word part": 0}
for name, pairs in D.blimp_pairs("dev").items():
    ok = {k: 0 for k in tot}
    for good, bad in pairs:
        s = []
        for toks in (good, bad):
            ids = model.ids(["."] + toks)
            parts = np.empty((len(ids) - 1, 2))
            model.score_ids(ids, parts)
            lk2 = inside_kinds(ids, model.kind[ids], M)
            lkk, lw = parts[:, 0], parts[:, 1]
            s.append((lkk.sum() + lw.sum(), lkk.sum() + mixed(lw, lk2, SHARE).sum(),
                      lkk.sum() + np.where(np.isnan(lk2), lw, lk2).sum(), lkk.sum(), lkk.sum() + 0.5 * lw.sum()))
        for j, k in enumerate(tot):
            ok[k] += s[0][j] > s[1][j]
    rows.append((name, {k: ok[k] / len(pairs) for k in ok}))
means = {k: float(np.mean([r[1][k] for r in rows])) for k in tot}
print("\nopen half of the exam (%.0f s):" % (time.time() - t1))
for k in tot:
    print("  %-18s %.2f" % (k, 100 * means[k]))
print("\nfamilies that moved by 3 points or more (as it is -> mixed):")
for name, r in sorted(rows, key=lambda x: x[1]["as it is"] - x[1]["mixed"]):
    if abs(r["mixed"] - r["as it is"]) >= 0.03:
        print("  %-50s %5.1f -> %5.1f   (kinds guess only %5.1f, no word part %5.1f)" % (
            name[:50], 100 * r["as it is"], 100 * r["mixed"], 100 * r["kinds guess only"], 100 * r["no word part"]))
json.dump({"words": int(len(train)), "C": C, "m": M, "share": SHARE, "held_bits": {"as it is": float(base_bits), "mixed": float(best[0])},
           "means": means, "families": {n_: r for n_, r in rows}},
          open(os.path.join(F.HERE, "runs", "inside_%dk_%d.json" % (len(train) // 1000, C)), "w"), indent=1)
