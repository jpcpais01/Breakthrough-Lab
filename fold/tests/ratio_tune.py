"""Pick the settings of the chain of ratios on the first half of the held-out text; the second half is for the report.

    python tests/ratio_tune.py ["a,a_pair,w2,w34,wfar" ...]
"""
import sys, os, time, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, ratio as RT

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
h1, h2 = held[:len(held) // 2], held[len(held) // 2:]
print("kinds only: first half %.4f, second half %.4f bits per kind" % (-model.kind_logs(h1).mean(), -model.kind_logs(h2).mean()), flush=True)
tables = None
best = None
grid = list(itertools.product((1.0, 1.5, 2.0, 3.0), (2.0,), (0.7, 1.0), (0.3, 0.5, 0.7), (0.2, 0.3, 0.4)))
grid += [(1.5, 1.0, 1.0, 0.5, 0.3), (1.5, 4.0, 1.0, 0.5, 0.3), (1.5, 8.0, 1.0, 0.5, 0.3)]
if len(sys.argv) > 1:
    grid = [tuple(float(x) for x in arg.split(",")) for arg in sys.argv[1:]]
for a, a_pair, w2, w34, wfar in grid:
    v = RT.Ratio(model, train, a, a_pair, w2, w34, wfar, tables=tables)
    tables = v.tables
    b1 = -v.kind_logs(h1).mean()
    b2 = -v.kind_logs(h2).mean()
    mark = ""
    if best is None or b1 < best[0]:
        best = (b1, b2, (a, a_pair, w2, w34, wfar))
        mark = " *"
    print("a %g a_pair %g w2 %g w34 %g wfar %g: first half %.4f, second half %.4f%s" % (a, a_pair, w2, w34, wfar, b1, b2, mark), flush=True)
print("best on the first half: %s -> second half %.4f" % (best[2], best[1]))
