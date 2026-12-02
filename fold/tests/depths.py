"""Several depths of folding read side by side (each depth a reading of its own, all readings
multiplied with equal powers) against one deep stack.

    python tests/depths.py a.npy,b.npy,c.npy  d.npy ...
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, probe as PR
from frames import frames, gaps

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
half = len(held) // 2
for arg in sys.argv[1:]:
    paths = arg.split(",")
    t1 = time.time()
    model = F.Fold(train, words, C=400, rules=[np.load(p) for p in paths], log=lambda *a: None)
    kb = -model.kind_logs(held[half:], step=2).mean()
    hb = F.held_bits(model, held[half:])
    pr = PR.run(model, train, words)
    print("%s | %d readings | kind bits %.4f | word bits %.3f | %s | %.0f s" % (
        arg, len(model.lam), kb, hb, PR.line(pr), time.time() - t1), flush=True)
    if os.environ.get("FRAMES"):
        frames(model, train, words, per=100)
        gaps(model, train, words, per=100)
