"""Word-by-word look at the number probe for a few rare nouns. python tests/looknum.py WORDS [name=value ...]"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import exam, rhyme
from common import encode
n = int(sys.argv[1])
sym, starts, itos = exam.base_stream("A")
stoi = {w: i for i, w in enumerate(itos)}
stream = exam.make_stream(sym, starts, stoi, n)
sets = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in sys.argv[2:]}
m = rhyme.make(len(itos), len(stream) + 8192, len(stream), sets)
m.read(stream)
nouns = [x for x in exam.number_nouns(stream, itos, stoi) if 5 <= x[2] < 30]
rng = np.random.RandomState(1)
uni = np.bincount(stream, minlength=len(itos))
dot = stoi["."]
for s, p, c in [nouns[k] for k in rng.permutation(len(nouns))[:10]]:
    print("==", itos[s], uni[s], m.kin(itos, s)[:8])
    print("  ", itos[p], uni[p], m.kin(itos, p)[:8])
    for good, bad in exam.NUM_FRAMES:
        out = []
        for f in (good, bad):
            e = [dot] + encode(f.format(s=itos[s], p=itos[p]).split(), stoi)
            lp = m.score(e)
            out.append("%-28s %6.1f [%s]" % (f.format(s=itos[s], p=itos[p]), lp.sum(), " ".join("%.1f" % -v for v in lp)))
        print("   %s  %s | %s" % ("ok " if float(out[0].split()[-1 - len(good.split())]) > float(out[1].split()[-1 - len(bad.split())]) else "BAD", out[0], out[1]))
