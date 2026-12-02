"""The three race counters, each with its spotter, mixed word by word.

    python tests/spot_mix.py _v2          # reads runs/spot_{399,199,299}_v2.pkl written by spot.py
"""
import sys, os, pickle, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")
tag = sys.argv[1] if len(sys.argv) > 1 else "_v2"
names = [399, 199, 299]
rs = [pickle.load(open(os.path.join(RUNS, "spot_%d%s.pkl" % (c, tag)), "rb")) for c in names]
base = json.load(open(os.path.join(RUNS, "forget_3counters.json")))["A"]["families"]      # the three counters without it


def mixed(rs):
    fam = {}
    for f in rs[0]["pairs"]:
        ok = 0
        for i in range(len(rs[0]["pairs"][f])):
            g = np.array([r["pairs"][f][i][0] for r in rs]); b = np.array([r["pairs"][f][i][1] for r in rs])
            ok += np.log2(np.exp2(g).mean(0)).sum() > np.log2(np.exp2(b).mean(0)).sum()
        fam[f] = ok / len(rs[0]["pairs"][f])
    bits = float(-np.log2(np.exp2(np.array([r["held"] for r in rs])).mean(0)).mean())
    return 100 * float(np.mean(list(fam.values()))), bits, fam


for k in range(1, len(rs) + 1):
    m, bits, fam = mixed(rs[:k])
    print("%-16s open half %.2f | %.4f bits per word | %.0f s of processor time" % ("+".join(str(c) for c in names[:k]), m, bits, sum(r["seconds"] for r in rs[:k])))
b = 100 * float(np.mean(list(base.values())))
print("the three without the spotter: %.2f | with: %.2f (%+.2f)" % (b, m, m - b))
moved = sorted((100 * (fam[f] - base[f]), f) for f in fam)
print("most lost: " + ", ".join("%s %+.1f" % (f, d) for d, f in moved[:6]))
print("most gained: " + ", ".join("%s %+.1f" % (f, d) for d, f in moved[-10:]))
json.dump({"open_half": m, "bits": bits, "base": b, "families": {f: [100 * base[f], 100 * fam[f]] for f in fam}}, open(os.path.join(RUNS, "spot_mix%s.json" % tag), "w"), indent=1)
