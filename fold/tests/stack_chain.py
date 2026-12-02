"""The chain of ratios on the plain words and on the folded stack: held-out bits and probes (no exam).

    python tests/stack_chain.py [plain8] [plain5] [stack] [votes0.5] ...
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, ratio2 as R2, probe as PR
from frames import frames, gaps

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "final", "fold_final.npz"))
assert np.array_equal(z["kinds"][:len(model.kind)], model.kind), "the frozen folds belong to other kinds"
T = z["rules"]
h1, h2 = held[:len(held) // 2], held[len(held) // 2:]
v = None
print("kinds only: %.4f bits per kind | %s" % (-model.kind_logs(h2).mean(), PR.line(PR.run(model, train, words))), flush=True)
for name in (sys.argv[1:] or ["plain8", "plain5", "stack"]):
    t0 = time.time()
    if name.startswith("votes"):          # votes0.5: the plain chain, and the folded stack votes with weight 0.5
        if v is None or v.V is None:
            v = R2.Chain(model, train, reading="plain", reach=8, votes=T)
        v.ws = float(name[5:])
    else:
        v = R2.Chain(model, train, reading=T if name == "stack" else "plain", reach=int(name[5:] or 8) if name.startswith("plain") else 8)
    t1 = time.time()
    print("%s: counted in %.0f s, %d keys | %.4f bits per kind (first half %.4f) | %s | %.0f s" % (
        name, t1 - t0, v.filled, -v.kind_logs(h2).mean(), -v.kind_logs(h1).mean(), PR.line(PR.run(v, train, words)), time.time() - t1), flush=True)
    if os.environ.get("FRAMES"):
        frames(v, train, words, per=100)
        gaps(v, train, words, per=100)
    else:
        gaps(v, train, words, per=100, log=lambda s: print("    " + s, flush=True) if s.startswith("gap mean") else None)
