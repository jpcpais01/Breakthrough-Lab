"""Can folding fix long-distance grammar at all? Hand-written rules (a throwaway oracle, not
the method). Then the probes, frame by frame.

    python tests/oracle.py phrase|clause|off [trust]

phrase: determiners and adjectives fold into their noun, a preposition takes its noun in,
        a noun swallows the prepositional phrase after it.
clause: the same, and a subject folds into the verb or helper verb after it, a helper verb
        into the verb after it (so "what the man had found" reads as: what | found).
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, probe as PR, rules as RL
from frames import frames, gaps, VT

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
PRON = [k for k in kset("i you he she we they it") if k not in DET]
AUX = kset("had has have is are was were can could will would did does do should must may might")
VERB = [k for k in kset(" ".join(VT) + " know knew remembered forgot see saw like likes liked want wants get got give gave make take "
                        "find put say said says think thought go went come came eat ate read wrote") if k not in AUX and k not in NOUN]
mode = sys.argv[1] if len(sys.argv) > 1 else "phrase"
trust = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
print("kinds: %d determiners, %d prepositions, %d adjectives, %d nouns, %d pronouns, %d helper verbs, %d verbs" % (
    len(DET), len(PREP), len(ADJ), len(NOUN), len(PRON), len(AUX), len(VERB)))
NI = 2 * C
T = np.full((NI, NI), -1, dtype=np.int32)
for nk in NOUN:
    for d in DET + ADJ:
        if d not in NOUN:
            T[d, nk] = nk
    for p in PREP:
        T[p, nk] = p + C
        T[nk, p + C] = nk
if mode == "clause":
    for s in NOUN + PRON:
        for v in AUX + VERB:
            if T[s, v] < 0:
                T[s, v] = v
    for a in AUX:
        for v in VERB:
            T[a, v] = v
if mode == "off":
    T = None
else:
    np.save(os.path.join(D.DATA, "rules_oracle_%s.npy" % mode), T)
model = F.Fold(train, words, C=C0, rules=T, trust=trust, log=lambda *a: None)
half = len(held) // 2
kb = -model.kind_logs(held[half:], step=3).mean()
print("%s folds, power of the folded reading %.1f: %.4f bits per kind" % (mode, trust, kb))
frames(model, train, words, per=100)
gaps(model, train, words, per=100)
