"""Why does the same-kind route move a rare noun so little? python tests/soft.py WORDS word,word [name=value ...]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import exam, rhyme
from kn import prob as kn_prob
from common import encode
n = int(sys.argv[1])
sym, starts, itos = exam.base_stream("A")
stoi = {w: i for i, w in enumerate(itos)}
stream = exam.make_stream(sym, starts, stoi, n)
sets = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in sys.argv[3:]}
m = rhyme.make(len(itos), len(stream) + 8192, len(stream), sets)
m.read(stream)
V = len(itos)
def pkn(ctx, w):
    arr = np.array(encode(ctx, stoi) + [0], dtype=np.int32)
    return kn_prob(m.keys, m.cnt, m.tot, m.n1, m.n2, m.n3, m.nk, arr, len(arr) - 1, 0, w, V)
tok = float(m.sc[0])
for w in sys.argv[2].split(","):
    x = stoi[w]
    for ctx in (["look", "at", "this"], ["look", "at", "these"], ["the"]):
        base = pkn(ctx, x)
        q = base * m.par[rhyme.P_SELF] * m.uni[x] / m.W[x]
        parts = []
        for b, s in zip(m.Nb[x], m.NbL[x]):
            if b >= 0 and s > 0:
                pb = pkn(ctx, b)
                share = s * m.uni[x] / m.W[b]
                q += pb * share
                parts.append("%s P %.1e x%.2f keeps %.2f share %.1e" % (itos[b], pb, pb / (m.uni[b] / tok), m.par[rhyme.P_SELF] * m.uni[b] / m.W[b], share))
        lp = m.score(encode(["."] + ctx + [w], stoi))
        print("%-12s after %-14s seen %4d unigram %.1e base %.1e same-kind %.1e (x%.1f of base) final %.1e | %s" % (
            w, " ".join(ctx[-2:]), m.uni[x], m.uni[x] / tok, base, q, q / base, 2 ** lp[-1], "; ".join(parts[:5])))
