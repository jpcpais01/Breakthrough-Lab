"""Do the hand-written folds pay under the judge the search uses? Gain per kind of rule."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, probe as PR, search as S

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
kind = np.load(os.path.join(D.DATA, "kinds_%d_%d.npy" % (len(train), 400)))
C = int(kind.max()) + 1
NI = 2 * C
wid = {w: i for i, w in enumerate(words)}
kset = lambda ws: sorted({int(kind[wid[w]]) for w in ws.split() if w in wid})
DET = kset("the a an this that these those my your his her our their its some any every each no")
PREP = kset("near of behind to in on with at for from by under over about into beside")
ADJ = kset(" ".join(PR.ADJ))
nn = PR.number_nouns(train, words)
cnt = np.bincount(kind[[n[0] for n in nn] + [n[1] for n in nn]], minlength=C)
NOUN = [k for k in range(C) if cnt[k] >= 3 and k not in DET and k not in PREP]
ks = kind[train].astype(np.int32)
is_end = np.zeros(NI + 1, dtype=np.bool_)
for w in (".", "?", "!"):
    is_end[kind[wid[w]]] = True
gmap = np.arange(NI + 1, dtype=np.int32)[None, :].repeat(3, 0)
tr = S.Trial(ks, is_end, C, gmap, step=5, trust=float(sys.argv[1]) if len(sys.argv) > 1 else 0.5)
for mode in ("left", "sat", "mark"):
    T = np.full((NI, NI), -1, dtype=np.int32)
    typ = {}
    for nk in NOUN:
        for d in DET:
            if d not in NOUN:
                T[d, nk] = nk; typ[(d, nk)] = "determiner into noun"
        for d in ADJ:
            if d not in NOUN and d not in DET:
                T[d, nk] = nk; typ[(d, nk)] = "adjective into noun"
        if mode != "left":
            for p in PREP:
                T[p, nk] = p + C; typ[(p, nk)] = "preposition takes noun in"
                if mode == "mark":
                    T[nk, p + C] = nk + C; typ[(nk, p + C)] = "noun takes the phrase in"
                    T[nk + C, p + C] = nk + C; typ[(nk + C, p + C)] = "noun takes the phrase in"
    out, score, used, sure = tr.run(T)
    print("%s: gain %.4f bits per word" % (mode, out.mean()))
    agg = {}
    for (a, b), t in typ.items():
        s, u = agg.get(t, (0.0, 0.0))
        agg[t] = (s + score[a, b], u + used[a, b])
    for t, (s, u) in agg.items():
        print("    %-28s %9.0f bits over %8.0f places = %+.3f per place" % (t, s, u, s / max(u, 1)))
    sys.stdout.flush()
