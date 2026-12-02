"""Should the exact words also have a say on the next kind? Held-out bits and the probes
for several powers of their guess.

    python tests/words_say.py off|rules.npy 0 0.25 0.5 0.75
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
for wv in sys.argv[2:]:
    model.words_say = float(wv)
    t1 = time.time()
    hb = F.held_bits(model, held[half:])
    pr = PR.run(model, train, words)
    print("%s words say %.2f | word bits %.3f | %s | %.0f s" % (os.path.basename(path), model.words_say, hb, PR.line(pr), time.time() - t1), flush=True)
    gaps(model, train, words, per=100)
