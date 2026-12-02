"""Held-out bits and the home-made probe for rule tables, without touching BLiMP.

    python tests/fold_bits.py off data/rules_s1.npy[:trust] ...
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, probe as PR
from frames import frames

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
half = len(held) // 2
model = None
for arg in sys.argv[1:]:
    path, _, trust = arg.partition(":")
    trust = float(trust) if trust else 0.5
    T = None if path == "off" else np.load(path)
    t1 = time.time()
    if model is None or path != last:
        model = F.Fold(train, words, C=400, rules=T, trust=trust, log=lambda *a: None)
    else:
        model.lam = np.array([1.0 - trust, trust])
    last = path
    kb = -model.kind_logs(held[half:]).mean()
    hb = F.held_bits(model, held[half:])
    pr = PR.run(model, train, words)
    print("%-28s trust %.1f rules %5d | kind bits %.4f | word bits %.3f | %s | %.0f s" % (
        os.path.basename(path), trust, 0 if T is None else (T >= 0).sum(), kb, hb, PR.line(pr), time.time() - t1), flush=True)
    if os.environ.get("FRAMES"):
        frames(model, train, words, per=100)
