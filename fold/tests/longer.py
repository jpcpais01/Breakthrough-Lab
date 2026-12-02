"""Control: is the folded reading more than a longer memory? Held-out bits per kind of the
plain kind 5-gram, a plain 6-gram, and the geometric mean of the two."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, chain as CH, probe as PR
RW = F.RW
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
half = len(held) // 2
five = CH.suffix((RW + 4, RW + 3, RW + 2, RW + 1), (0, 0, 0, 0))
six = CH.suffix((RW + 5, RW + 4, RW + 3, RW + 2, RW + 1), (0, 0, 0, 0, 0))
model = F.Fold(train, words, C=400, rules=None, witnesses=(five, six), mode=1, bits_k=27, log=lambda *a: None)
for lam in ((1.0, 0.0), (0.0, 1.0), (0.5, 0.5)):
    model.lam = np.array(lam)
    kb = -model.kind_logs(held[half:], step=2).mean()
    pr = PR.run(model, train, words)
    print("powers (5-gram %.1f, 6-gram %.1f): %.4f bits per kind | %s" % (lam[0], lam[1], kb, PR.line(pr)), flush=True)
