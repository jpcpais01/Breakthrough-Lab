"""The home-made probe with the witnesses averaged and multiplied (no folding)."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, probe as PR

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, witnesses=F.WITNESSES, bits_k=25)
half = len(held) // 2
for name, product, lam in (("average, equal", False, [.25, .25, .25, .25]), ("average, tuned", False, [.62, .27, .03, .08]),
                           ("product, equal", True, [.25, .25, .25, .25]), ("product, tuned", True, [.5, .2, .1, .25]),
                           ("product, 0.4 each", True, [.4, .4, .4, .4])):
    model.product = product
    model.lam = np.array(lam)
    t0 = time.time()
    hb = F.held_bits(model, held[half:half + 30000])
    pr = PR.run(model, train, words)
    print("%-18s word bits %.3f | %s | %.0f s" % (name, hb, PR.line(pr), time.time() - t0), flush=True)
