"""Ablations on the toy stream of word kinds. python tests/kinds.py name=value ... / name=value ..."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_small import class_stream, make
import rhyme as R
s, V = class_stream(40000)
variants = " ".join(sys.argv[1:]).split("/")
for v in variants:
    flags = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in v.split()}
    m = make(V, len(s), flags)
    lp = m.read(s)
    # how many listed kin are of the same kind (kinds are blocks of 12 after 4 loners)
    good = tot = 0
    for a in range(4, V):
        for b in m.Nb[a]:
            if b >= 0 and (m.NbL[a] + m.NbR[a])[list(m.Nb[a]).index(b)] > 0:
                tot += 1
                good += (a - 4) // 12 == (b - 4) // 12
    lam = (m.lamA + 0.25) / (m.lamB + 5.0)
    print("%-40s bits/word 2nd half %.3f | kin of the same kind %d/%d | soft %s kin1 %s" % (
        v or "default", -lp[20000:].mean(), good, tot, " ".join("%.2f" % x for x in lam[:, R.R_SOFT]), " ".join("%.2f" % x for x in lam[:, R.R_KIN1])))
