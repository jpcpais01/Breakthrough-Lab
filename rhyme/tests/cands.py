"""Show the stand-ins on trial for some words. python tests/cands.py WORDS word,word [name=value ...]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import exam, rhyme
n = int(sys.argv[1])
sym, starts, itos = exam.base_stream("A")
stoi = {w: i for i, w in enumerate(itos)}
stream = exam.make_stream(sym, starts, stoi, n)
sets = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in sys.argv[3:]}
m = rhyme.make(len(itos), len(stream) + 8192, len(stream), sets)
m.read(stream)
for w in sys.argv[2].split(","):
    i = stoi[w]
    print("==", w, "seen", int(m.uni[i]))
    rows = sorted([((m.CsL[i, k] + m.CsR[i, k]) / max(m.Cn[i, k], 1), itos[b], int(m.Cn[i, k]), m.CsL[i, k] / max(m.Cn[i, k], 1), m.CsR[i, k] / max(m.Cn[i, k], 1),
                    float(m.NbL[i, k]), float(m.NbR[i, k]), int(m.uni[b])) for k, b in enumerate(m.Nb[i]) if b >= 0], reverse=True)
    for r in rows:
        print("    %-14s %3d trials, mean bits before %5.2f after %5.2f, standing before %.2f after %.2f, seen %d" % (r[1], r[2], r[3], r[4], r[5], r[6], r[7]))
