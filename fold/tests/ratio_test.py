"""Settings of the chain of ratios on held-out bits and the home-made probes (no exam).

    python tests/ratio_test.py "a,a_pair,w2,w34,wfar" ...
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, ratio as RT, probe as PR
from frames import frames, gaps

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
h2 = held[len(held) // 2:]
print("kinds only: %.4f bits per kind | %s" % (-model.kind_logs(h2).mean(), PR.line(PR.run(model, train, words))), flush=True)
tables = None
for arg in sys.argv[1:]:
    a, a_pair, w2, w34, wfar = [float(x) for x in arg.split(",")]
    t0 = time.time()
    v = RT.Ratio(model, train, a, a_pair, w2, w34, wfar, tables=tables)
    if tables is None:
        print("counted in %.0f s" % (time.time() - t0), flush=True)
    tables = v.tables
    t0 = time.time()
    print("a %g a_pair %g w2 %g w34 %g wfar %g: %.4f bits per kind | %s | %.0f s" % (
        a, a_pair, w2, w34, wfar, -v.kind_logs(h2).mean(), PR.line(PR.run(v, train, words)), time.time() - t0), flush=True)
    if os.environ.get("FRAMES"):
        frames(v, train, words, per=100)
        gaps(v, train, words, per=100)
    else:
        gaps(v, train, words, per=100, log=lambda s: print("    " + s, flush=True) if s.startswith("gap mean") else None)
