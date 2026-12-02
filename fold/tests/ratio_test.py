"""Settings of the chain of ratios on held-out bits and the home-made probes (no exam).

    python tests/ratio_test.py "a,a_pair,w2,w34,wfar[,classes such as 16+64[,2 or 1: the nearest kind in 16 or 64 groups for the votes]]" ...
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
tables, had = None, None
for arg in sys.argv[1:]:
    v6 = arg.split(",")
    a, a_pair, w2, w34, wfar = [float(x) for x in v6[:5]]
    pool = tuple(int(x) for x in v6[5].split("+") if int(x)) if len(v6) > 5 else ()
    near = int(v6[6]) if len(v6) > 6 else 2
    if (pool, near) != had:
        tables, had = None, (pool, near)
    t0 = time.time()
    v = RT.Ratio(model, train, a, a_pair, w2, w34, wfar, tables=tables, pool=pool, near=near)
    if tables is None:
        print("counted in %.0f s (classes of the next kind: %s)" % (time.time() - t0, pool), flush=True)
        if pool:
            tg = v.tables[6]
            for ws in (("dog", "dogs", "cat", "cats", "boy", "boys"), ("is", "are", "was", "were", "runs", "run"), ("this", "these", "that", "those", "a", "the")):
                print("    classes: " + "  ".join("%s %s" % (w, "/".join(str(int(tg[q, model.kind[model.wid[w]]])) for q in range(len(pool)))) for w in ws if w in model.wid), flush=True)
    tables = v.tables
    t0 = time.time()
    print("a %g a_pair %g w2 %g w34 %g wfar %g classes %s near %d: %.4f bits per kind | %s | %.0f s" % (
        a, a_pair, w2, w34, wfar, "+".join(str(x) for x in pool) or "none", (16, 64)[2 - near], -v.kind_logs(h2).mean(), PR.line(PR.run(v, train, words)), time.time() - t0), flush=True)
    if os.environ.get("FRAMES"):
        frames(v, train, words, per=100)
        gaps(v, train, words, per=100)
    else:
        gaps(v, train, words, per=100, log=lambda s: print("    " + s, flush=True) if s.startswith("gap mean") else None)
