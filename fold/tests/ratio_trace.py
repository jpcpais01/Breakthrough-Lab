"""Trace the chain of ratios at one place: what each step does to two candidate words.

    python tests/ratio_trace.py "look at these big" dogs dog [pool]
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, ratio as RT

ctx, good, bad = sys.argv[1].split(), sys.argv[2], sys.argv[3]
pool = int(sys.argv[4]) if len(sys.argv) > 4 else 2
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
v = RT.Ratio(model, train, 2, 2, 0.5, 0.3, 0.3, pool=pool)
c0, c1, c2, keys, cnt, pairs, tg, tbase, tsize, toff, c1p, c2p = v.tables
C, a = v.C, v.a


def look(key):
    s = RT.hslot(keys, key)
    return float(cnt[s]) if keys[s] != RT.ZERO else 0.0


def trace(ctx, cands):
    ids = model.ids(["."] + ctx)
    ks = model.kind[ids].astype(np.int64)
    kc = [int(model.kind[model.wid[w]]) for w in cands]
    print("context kinds:", ks.tolist(), "| candidates:", dict(zip(cands, kc)),
          "| their classes:", [[int(tg[q, k]) for q in range(pool)] for k in kc])
    out = v.p0.copy()
    i = len(ks)
    dep = min(len(ks), 8)
    x1 = ks[-1]
    g = v.grp[x1]
    show = lambda tag: print("  %-34s %s   ratio good/bad %.2f" % (tag, "  ".join("%s %.5f" % (w, out[k]) for w, k in zip(cands, kc)), out[kc[0]] / out[kc[1]]))
    show("start (how common the kind is)")
    for m in range(1, min(dep, 4) + 1):
        f = ks[-m]
        f4 = ks[-4] if m == 4 else 0
        if m == 1:
            t = v.n1[x1]
        elif m == 2:
            t = v.n2[f, x1]
        else:
            t = look(RT.pack(m, f4, ks[-3], ks[-2], x1, RT.ANY))
        if t > 0:
            for q in range(pool):
                S = int(tsize[q])
                mass = np.bincount(tg[q], weights=out, minlength=S)
                if m == 1:
                    c = c1p[x1, toff[q]:toff[q] + S].astype(float)
                elif m == 2:
                    c = c2p[f, x1, toff[q]:toff[q] + S].astype(float)
                else:
                    c = np.array([look(RT.pack(m, f4, ks[-3], ks[-2], x1, int(tbase[q]) + j)) for j in range(S)])
                rr = (c + a) / (t * mass + a)
                out = out * rr[tg[q]]
                out /= out.sum()
                show("%d back, %d classes (t %d; seen %s, expected %s)" % (m, S, t, "/".join("%d" % c[tg[q, k]] for k in kc), "/".join("%.1f" % (t * mass[tg[q, k]]) for k in kc)))
        if t == 0:
            c = np.zeros(C)
        elif m == 1:
            c = c1[x1].astype(float)
        elif m == 2:
            c = c2[f, x1].astype(float)
        else:
            c = np.array([look(RT.pack(m, f4, ks[-3], ks[-2], x1, k)) for k in range(C)])
        w = 0.0 if m == 1 else (v.w2 if m == 2 else v.w34)
        prior = np.ones(C) if m == 1 else v.R[m - 2, f, g].astype(float) ** w
        e = t * out
        out = out * (c + a * prior) / (e + a)
        out /= out.sum()
        show("%d back, kinds (seen %s, expected %s, vote %s)" % (m, "/".join("%d" % c[k] for k in kc), "/".join("%.1f" % e[k] for k in kc), "/".join("%.2f" % prior[k] for k in kc)))
    for d in range(5, dep + 1):
        out = out * v.R[d - 2, ks[-d], g].astype(float) ** v.wfar
        out /= out.sum()
        show("%d back, vote only" % d)


trace(ctx, [good, bad])
for extra in os.environ.get("MORE", "").split(";"):
    if extra.strip():
        p = extra.strip().split("|")
        trace(p[0].split(), [p[1].strip(), p[2].strip()])
