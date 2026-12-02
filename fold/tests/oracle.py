"""Can folding fix long-distance agreement at all? Hand-written rules (a throwaway oracle, not
the method): determiners and adjectives fold into their noun, a preposition takes its noun in,
and a noun swallows the prepositional phrase after it. Then the probe, frame by frame."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, probe as PR, rules as RL
from frames import frames

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
C0 = 400
kind = np.load(os.path.join(D.DATA, "kinds_%d_%d.npy" % (len(train), C0)))
C = int(kind.max()) + 1
wid = {w: i for i, w in enumerate(words)}
kset = lambda ws: sorted({int(kind[wid[w]]) for w in ws.split() if w in wid})
DET = kset("the a an this that these those my your his her our their its some any every each no")
PREP = kset("near of behind to in on with at for from by under over about into beside")
ADJ = kset(" ".join(PR.ADJ))
nn = PR.number_nouns(train, words)
cnt = np.bincount(kind[[n[0] for n in nn] + [n[1] for n in nn]], minlength=C)
NOUN = [k for k in range(C) if cnt[k] >= 3 and k not in DET and k not in PREP]
print("kinds: %d determiners, %d prepositions, %d adjectives, %d nouns" % (len(DET), len(PREP), len(ADJ), len(NOUN)))
NI = 2 * C
T = np.full((NI, NI), -1, dtype=np.int32)
mode = sys.argv[1] if len(sys.argv) > 1 else "all"
for nk in NOUN:
    for d in DET + ADJ:
        if d not in NOUN:
            T[d, nk] = nk
    if mode != "left":
        for p in PREP:
            T[p, nk] = p + C
            if mode == "mark":
                T[nk, p + C] = nk + C
                T[nk + C, p + C] = nk + C
            elif mode != "sat":
                T[nk, p + C] = nk
T = None if mode == "off" else T
model = F.Fold(train, words, C=C0, rules=T, witnesses=F.TWO, mode=1)
half = len(held) // 2
for w in (0.5, 0.7, 0.3):
    model.lam = np.array([1 - w, w])
    t0 = time.time()
    kb = -model.kind_logs(held[half:], step=3).mean()
    print("\n== geometric mean of the plain reading and the folded stack, power of the stack %.1f: %.4f bits per kind (%.0f s)" % (w, kb, time.time() - t0))
    frames(model, train, words, per=100)
