"""Kin quality on real text: do the kin of a singular noun tend to be singular nouns?
python tests/kinq.py WORDS module [name=value ...] [dump=path.npz]"""
import os, sys, importlib, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import exam
n = int(sys.argv[1]); mod = importlib.import_module(sys.argv[2])
sym, starts, itos = exam.base_stream("A")
stoi = {w: i for i, w in enumerate(itos)}
stream = exam.make_stream(sym, starts, stoi, n)
dump = [kv.split("=")[1] for kv in sys.argv[3:] if kv.startswith("dump=")]
sets = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in sys.argv[3:] if not kv.startswith("dump=")}
m = mod.make(len(itos), len(stream) + 8192, len(stream), sets)
t0 = time.time(); lp = m.read(stream)
print("bits/word 2nd half %.3f, %.0f s" % (-lp[len(lp)//2:].mean(), time.time() - t0))
nouns = exam.number_nouns(stream, itos, stoi)
sg = {a for a, b, c in nouns}; pl = {b for a, b, c in nouns}
if dump:
    np.savez(dump[0], Nb=m.Nb, CsL=m.CsL, CsR=m.CsR, Cn=m.Cn, uni=m.uni, nouns=np.array(nouns))
for side, S in (("before", m.NbL), ("after", m.NbR)):
    for name, lo, hi in (("rare", 5, 30), ("mid", 30, 300), ("common", 300, 10**9)):
        have = tot = match = known = 0
        for a, b, c in nouns:
            if not lo <= c < hi: continue
            for w, mine, other in ((a, sg, pl), (b, pl, sg)):
                tot += 1
                ks = [k for k, v in zip(m.Nb[w], S[w]) if k >= 0 and v > 0]
                have += len(ks) > 0
                match += sum(k in mine for k in ks); known += sum((k in mine) or (k in other) for k in ks)
        print("%-6s %-7s nouns: %4d words, %.2f have kin, of kin that are known nouns %.2f have the same number (%d)" % (side, name, tot, have / max(tot, 1), match / max(known, 1), known))
for w in "astronauts astronaut curtains protons parameters robots shades dogs dog".split():
    if w in stoi: print(w, m.kin(itos, w))
print("kin pairs before %d after %d; words with kin before %d after %d" % ((m.NbL > 0).sum(), (m.NbR > 0).sum(), ((m.NbL > 0).sum(1) > 0).sum(), ((m.NbR > 0).sum(1) > 0).sum()))
lam = (m.lamA + 0.25) / (m.lamB + 5.0)
for r in (mod.R_POOL, mod.R_SOFT, mod.R_KIN1, mod.R_KIN2):
    print("  share %-28s %s" % (mod.ROUTES[r], np.round(lam[:, r], 3)))
r = exam.number_probe(m, stream, itos, stoi)
print("number probe %.3f | " % r["MEAN"] + " | ".join("%s: det %.2f verb %.2f" % (k, v["det"], v["verb"]) for k, v in r.items() if k != "MEAN"))
if hasattr(m, "kinds"):
    for r in (mod.R_KIND, mod.R_KCTX):
        print("  share %-28s %s" % (mod.ROUTES[r], np.round(lam[:, r], 3)))
    for row in m.kinds(itos, 14, 10):
        print("  kind %-10s %5d words %7d seen | %s" % row)
