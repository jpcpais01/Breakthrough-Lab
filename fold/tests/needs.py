"""Needs: for each word, the smallest set of kinds and common words of which one is (almost) always
in its sentence, and the set it avoids. A sentence is penalised where a need is not met.

    python tests/needs.py             # 9.8M words, 399 kinds, the open half of the exam

Rules and line: DEVLOG.md, "Needs". A probe: penalties on whole sentences, exam only.
"""
import sys, os, json, time
import numpy as np
from numba import njit
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D, fold as F

W = int(os.environ.get("NEEDS_W", "1000"))          # common words that may be a need themselves
TAU = float(os.environ.get("NEEDS_TAU", "25"))      # bits a member of a set must pay
MINC = int(os.environ.get("NEEDS_MIN", "100"))      # a word needs this many sightings to get a rule
SPAN = 40
CAP_POS, CAP_NEG = 4000, 8000
rng = np.random.default_rng(0)
t0 = time.time()
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
C, V0 = model.C, len(words)
GC = int(os.environ.get("NEEDS_COMPANY", "0"))      # number of company groups (0 = none)
NF = 2 * C + 2 * W + 2 * (GC + 1)
kt = model.kind[train].astype(np.int32)
wid = {w: i for i, w in enumerate(words)}
END = np.zeros(V0, dtype=bool)
for p in (".", "?", "!"):
    END[wid[p]] = True

# sentence of every word: [sb, se)
n = len(train)
cut = np.zeros(n + 1, dtype=bool)
cut[starts[starts <= n]] = True
cut[1:][END[train]] = True                         # a sentence ends after . ? !
cut[0] = True; cut[n] = True
bounds = np.nonzero(cut)[0]
sid = np.searchsorted(bounds, np.arange(n), side="right") - 1
sb = bounds[sid].astype(np.int64); se = bounds[sid + 1].astype(np.int64)
print("model and sentences ready: %d sentences, %.0f s" % (len(bounds) - 1, time.time() - t0), flush=True)


GRP = np.full(V0, GC, dtype=np.int32)
if GC:
    from sentence_company import company_groups
    GRP = company_groups(train, V0, sb, se, W=W, G=GC)
    for wd in ("she", "katherine", "susan", "mark", "patients", "teenagers", "only", "even", "girl", "boy", "herself", "himself"):
        if wd in wid:
            g = GRP[wid[wd]]
            mates = [words[j] for j in np.nonzero(GRP[:20000] == g)[0][:14]]
            print("  %-10s group %3d: %s" % (wd, g, " ".join(mates)), flush=True)
OFFG = 2 * C + 2 * W


@njit(cache=True)
def fill(X, pos, sym, ks, sb, se, C, W, span, grp, GC):
    for i in range(len(pos)):
        p = pos[i]
        for q in range(max(sb[p], p - span), p):
            X[i, ks[q]] = 1.0
            if sym[q] < W:
                X[i, 2 * C + sym[q]] = 1.0
            if GC > 0 and grp[sym[q]] < GC:
                X[i, 2 * C + 2 * W + grp[sym[q]]] = 1.0
        for q in range(p + 1, min(se[p], p + span + 1)):
            X[i, C + ks[q]] = 1.0
            if sym[q] < W:
                X[i, 2 * C + W + sym[q]] = 1.0
            if GC > 0 and grp[sym[q]] < GC:
                X[i, 2 * C + 2 * W + GC + 1 + grp[sym[q]]] = 1.0


def info(a, b, pi):
    """bits per word of the kind that knowing "one of the set is there" gives about "it is this word"."""
    def h(p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    c1 = pi * a + (1 - pi) * b
    p1 = pi * a / np.maximum(c1, 1e-12)
    p0 = pi * (1 - a) / np.maximum(1 - c1, 1e-12)
    return h(pi) - c1 * h(p1) - (1 - c1) * h(p0)


def cover(Xp, Xn, pi, nk, tau, maxlen=8):
    """Greedy set S of features: "one of S is there" is common with the word (Xp) and less so with the rest (Xn)."""
    n1, n0 = len(Xp), len(Xn)
    up = np.ones(n1, dtype=np.float32); un = np.ones(n0, dtype=np.float32)
    S, cur = [], 0.0
    while len(S) < maxlen:
        sp = up @ Xp; sn = un @ Xn
        a = (n1 - up.sum() + sp) / n1; b = (n0 - un.sum() + sn) / n0
        g = info(a, b, pi)
        g[sp / max(up.sum(), 1.0) <= sn / max(un.sum(), 1.0)] = -1.0      # must favour the word among those not yet covered
        f = int(np.argmax(g))
        if (g[f] - cur) * nk < tau:
            break
        S.append(f); cur = float(g[f])
        up = up * (1.0 - Xp[:, f]); un = un * (1.0 - Xn[:, f])
    a = (n1 - up.sum() + 0.5) / (n1 + 1.0); b = (n0 - un.sum() + 0.5) / (n0 + 1.0)
    return S, float(a), float(b)


def name(f):
    if f < C: return "kind%d<" % f
    if f < 2 * C: return ">kind%d" % (f - C)
    if f < 2 * C + W: return words[f - 2 * C] + "<"
    if f < OFFG: return ">" + words[f - 2 * C - W]
    if f < OFFG + GC + 1: return "group%d<" % (f - OFFG)
    return ">group%d" % (f - OFFG - GC - 1)


# ---- which words get a rule: those of the exam with enough sightings
bl = D.blimp_pairs("dev")
voc = sorted(set(w for ps in bl.values() for g, b in ps for w in g + b))
cnt = np.bincount(train, minlength=V0)
kcount = np.bincount(kt, minlength=C)
order = np.argsort(kt, kind="stable")              # places of each kind
kstart = np.concatenate([[0], np.cumsum(kcount)])
worder = np.argsort(train, kind="stable")
wstart = np.concatenate([[0], np.cumsum(cnt)])
RULE = {}
t1 = time.time()
show = {"herself", "themselves", "himself", "itself", "ever", "these", "are", "is", "any", "yet", "what", "who"}
for w in voc:
    i = wid.get(w)
    if i is None or cnt[i] < MINC:
        continue
    k = int(model.kind[i])
    pos = worder[wstart[i]:wstart[i + 1]]
    rest_n = kcount[k] - cnt[i]
    if rest_n >= MINC:
        allk = order[kstart[k]:kstart[k + 1]]
        neg = allk[train[allk] != i]
        pi = cnt[i] / kcount[k]; nk = kcount[k]
    else:                                           # the word is its whole kind: compare with any other word
        neg = rng.integers(0, n, size=CAP_NEG)
        neg = neg[train[neg] != i]
        pi = cnt[i] / n; nk = min(n, 50 * cnt[i])
    if len(pos) > CAP_POS: pos = rng.choice(pos, CAP_POS, replace=False)
    if len(neg) > CAP_NEG: neg = rng.choice(neg, CAP_NEG, replace=False)
    Xp = np.zeros((len(pos), NF), dtype=np.float32); Xn = np.zeros((len(neg), NF), dtype=np.float32)
    fill(Xp, pos.astype(np.int64), train, kt, sb, se, C, W, SPAN, GRP, GC)
    fill(Xn, neg.astype(np.int64), train, kt, sb, se, C, W, SPAN, GRP, GC)
    need, a, b = cover(Xp, Xn, pi, nk, TAU)
    avoid, b2, a2 = cover(Xn, Xp, 1 - pi, nk, TAU)   # what the rest has and the word lacks
    r = {}
    if need:                                        # need not met: P(word | none there) / P(word)
        r["need"] = (need, float(np.log2((1 - a) / (pi * (1 - a) + (1 - pi) * (1 - b)))))
    if avoid:                                       # avoided company there: P(word | one there) / P(word)
        r["avoid"] = (avoid, float(np.log2(a2 / (pi * a2 + (1 - pi) * b2))))
    if r:
        RULE[i] = r
    if w in show:
        print("  %-11s (%d sightings, kind of %d)" % (w, cnt[i], kcount[k]))
        if need: print("      needs one of: %s   | has one %.3f of the time, the rest %.3f | not met: %.1f bits" % (" ".join(name(f) for f in need), a, b, r["need"][1]))
        if avoid: print("      avoids: %s   | has one %.3f of the time, the rest %.3f | there: %.1f bits" % (" ".join(name(f) for f in avoid), a2, b2, r["avoid"][1]))
print("%d of %d exam words got a rule (%d with a need, %d with something to avoid), %.0f s" % (
    len(RULE), len(voc), sum("need" in r for r in RULE.values()), sum("avoid" in r for r in RULE.values()), time.time() - t1), flush=True)


def feats(ids, ks, p):
    s = set()
    for q in range(max(1, p - SPAN), p):            # ids[0] is the full stop before the sentence
        s.add(int(ks[q]))
        if ids[q] < W: s.add(2 * C + int(ids[q]))
        if GC and ids[q] < V0 and GRP[ids[q]] < GC: s.add(OFFG + int(GRP[ids[q]]))
    for q in range(p + 1, min(len(ids), p + SPAN + 1)):
        s.add(C + int(ks[q]))
        if ids[q] < W: s.add(2 * C + W + int(ids[q]))
        if GC and ids[q] < V0 and GRP[ids[q]] < GC: s.add(OFFG + GC + 1 + int(GRP[ids[q]]))
    return s


def penalties(ids, ks):
    pn = pa = 0.0
    for p in range(1, len(ids)):
        r = RULE.get(int(ids[p]))
        if r is None:
            continue
        s = feats(ids, ks, p)
        if "need" in r and not s.intersection(r["need"][0]):
            pn += r["need"][1]
        if "avoid" in r and s.intersection(r["avoid"][0]):
            pa += r["avoid"][1]
    return pn, pa


t2 = time.time()
rows = []
keys = ("as it is", "needs", "needs and avoids", "avoids")
for fam, pairs in bl.items():
    ok = {k: 0 for k in keys}; fired = 0
    for good, bad in pairs:
        s = []
        for toks in (good, bad):
            ids = model.ids(["."] + toks)
            base = model.score_ids(ids).sum()
            pn, pa = penalties(ids, model.kind[ids])
            s.append((base, base + pn, base + pn + pa, base + pa, pn, pa))
        for j, k in enumerate(keys):
            ok[k] += s[0][j] > s[1][j]
        fired += (s[0][4] != s[1][4]) or (s[0][5] != s[1][5])
    rows.append((fam, {k: ok[k] / len(pairs) for k in keys}, fired / len(pairs)))
means = {k: float(np.mean([r[1][k] for r in rows])) for k in keys}
print("\nopen half of the exam (%.0f s):" % (time.time() - t2))
for k in keys:
    print("  %-18s %.2f" % (k, 100 * means[k]))
print("\nfamilies that moved by 2 points or more (as it is -> needs | needs and avoids), and the share of pairs a rule tells apart:")
for fam, r, fr in sorted(rows, key=lambda x: x[1]["as it is"] - x[1]["needs"]):
    if abs(r["needs"] - r["as it is"]) >= 0.02 or abs(r["needs and avoids"] - r["as it is"]) >= 0.02:
        print("  %-50s %5.1f -> %5.1f | %5.1f   %.2f" % (fam[:50], 100 * r["as it is"], 100 * r["needs"], 100 * r["needs and avoids"], fr))
json.dump({"W": W, "tau": TAU, "min": MINC, "means": means, "families": {f: dict(r, told_apart=fr) for f, r, fr in rows},
           "rules": {words[i]: {k: ([name(f) for f in v[0]], v[1]) for k, v in r.items()} for i, r in RULE.items()}},
          open(os.path.join(F.HERE, "runs", "needs_%d_%g%s.json" % (W, TAU, "_company%d" % GC if GC else "")), "w"), indent=1)
