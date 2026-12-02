"""Settings of the product back-off on held-out bits and the home-made probes (no exam).

    python tests/product_test.py "a,w,reach,first,cond,w_far,left" ...
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, product as P, probe as PR
from frames import frames, gaps

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
h2 = held[len(held) // 2:]
print("kinds only: %.4f bits per kind | %s" % (-model.kind_logs(h2).mean(), PR.line(PR.run(model, train, words))), flush=True)
counts = {}
for arg in sys.argv[1:]:
    a, w, reach, first, cond, w_far, left = [float(x) for x in arg.split(",")]
    t0 = time.time()
    key = (cond, reach, left)
    v = P.Product(model, train, a, w, int(reach), int(first), int(cond), w_far, counts.get(key), int(left))
    counts = {key: v.counts}
    print("a %g w %g reach %d first %d cond %d w_far %g left %d: %.4f bits per kind | %s | %.0f s" % (
        a, w, reach, first, cond, w_far, left, -v.kind_logs(h2).mean(), PR.line(PR.run(v, train, words)), time.time() - t0), flush=True)
    if os.environ.get("FRAMES"):
        frames(v, train, words, per=100)
        gaps(v, train, words, per=100)
    else:
        gaps(v, train, words, per=100, log=lambda s: print("    " + s, flush=True))
