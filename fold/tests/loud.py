"""Should the kinds speak louder than the words? Held-out bits and the probes for several
powers of the kinds' guess.

    python tests/loud.py off|rules.npy 1 1.5 2 3
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, probe as PR
from frames import frames, gaps

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
half = len(held) // 2
path = sys.argv[1]
T = None if path == "off" else np.load(path)
model = F.Fold(train, words, C=400, rules=T, log=lambda *a: None)
for g in sys.argv[2:]:
    model.loud = float(g)
    t1 = time.time()
    hb = F.held_bits(model, held[half:])
    pr = PR.run(model, train, words)
    print("%s loud %.2f | word bits %.3f | %s | %.0f s" % (os.path.basename(path), model.loud, hb, PR.line(pr), time.time() - t1), flush=True)
