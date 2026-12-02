"""Look at single exam pairs word by word. python tests/look.py WORDS paradigm [paradigm ...]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common, exam, rhyme
from kn import KN

n = int(sys.argv[1])
sym, starts, itos = exam.base_stream("A")
stoi = {w: i for i, w in enumerate(itos)}
stream = exam.make_stream(sym, starts, stoi, n)
kn = KN(len(itos), len(stream) + 8192, bits=int(np.ceil(np.log2(4.2 * len(stream)))))
kn.read(stream)
rh = rhyme.make(len(itos), len(stream) + 8192, len(stream), {})
rh.read(stream)
dev = common.load_blimp("dev")
dot = stoi["."]
for name in sys.argv[2:]:
    print("=====", name)
    for g, b in dev[name][:int(os.environ.get("NPAIRS", 5))]:
        for label, s in (("good", g), ("bad ", b)):
            e = [dot] + common.encode(s, stoi)
            a, c = kn.score(e), rh.score(e)
            print(label, "KN %7.2f  Rhyme %7.2f | " % (a.sum(), c.sum()) +
                  "  ".join("%s %.1f/%.1f" % (itos[t] if t else "<" + w + ">", -x, -y) for t, w, x, y in zip(e[1:], s, a, c)))
        print()
    for w in os.environ.get("KIN", "").split():
        print(w, rh.kin(itos, w))
