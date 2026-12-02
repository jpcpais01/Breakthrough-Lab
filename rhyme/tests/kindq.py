"""What does the kind route say for a rare word? python tests/kindq.py WORDS word,word [name=value ...]"""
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
V = len(itos); tok = float(m.sc[0])
def p1(ctx, w):
    arr = np.array(encode(ctx, stoi) + [0], dtype=np.int32)
    return kn_prob(m.keys, m.cnt, m.tot, m.n1, m.n2, m.n3, m.nk, arr, len(arr) - 1, 0, w, V)
def p2(ctx, c):
    arr = np.array(encode(ctx, stoi) + [0], dtype=np.int32)
    return kn_prob(m.k2keys, m.k2cnt, m.k2tot, m.k2n1, m.k2n2, m.k2n3, m.k2nk, arr, len(arr) - 1, 0, c, V)
for w in sys.argv[2].split(","):
    x = stoi[w]; c = int(m.kind[x])
    chain = [w]; r = x
    for _ in range(8):
        ks = [(min(l, rr), b) for b, l, rr in zip(m.Nb[r], m.NbL[r], m.NbR[r]) if b >= 0 and l > 0 and rr > 0]
        if not ks: break
        r = max(ks)[1]; chain.append(itos[r])
    print("== %s seen %d, kind %s (kind seen %d, as a word %d, prior of the kind %.4f) | chain now: %s" % (
        w, m.uni[x], itos[c], m.U[c], m.uni[c], m.U[c] / tok, " > ".join(chain)))
    for ctx in (["this"], ["these"], ["the"], ["look", "at", "this"], ["look", "at", "these"]):
        pc = p2(ctx, c); base = p1(ctx, x); q = pc * m.uni[x] / m.U[c]
        print("   after %-14s P(kind) %.4f (x%.1f of its prior) | word: pooled %.1e kind route %.1e (x%.1f)" % (
            " ".join(ctx), pc, pc / (m.U[c] / tok), base, q, q / base))
print("kinds table: distinct grams %d; unigram total %d" % ((m.k2keys != 0).sum(), m.k2nk[0, 0]))
