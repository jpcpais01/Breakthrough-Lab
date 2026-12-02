"""Settings of the veto on held-out bits and the home-made probes (no exam).

    python tests/veto_test.py "kappa,floor,spare,low" ...
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, veto as V, probe as PR
from frames import frames, gaps

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
h2 = held[len(held) // 2:]
print("kinds only: %.4f bits per kind" % -model.kind_logs(h2).mean(), flush=True)
for arg in sys.argv[1:]:
    kappa, floor, spare, low = [float(x) for x in arg.split(",")]
    v = V.Veto(model, kappa, floor, spare, int(low))
    t0 = time.time()
    print("kappa %g floor %g spare %g from level %d: %.4f bits per kind | %s" % (
        kappa, floor, spare, low, -v.kind_logs(h2).mean(), PR.line(PR.run(v, train, words))), flush=True)
    if os.environ.get("FRAMES"):
        frames(v, train, words, per=100)
        gaps(v, train, words, per=100)
