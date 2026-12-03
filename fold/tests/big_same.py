"""Counting in heaps (fast.Words.big) and the kinds' counts in pieces: the same tables as the one sort?
And with the runs seen once left out: the same scores as the full table with the switch?

    python tests/big_same.py 3000000 [kinds] [heaps]
"""
import sys, os, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fast as FA, kinds_fast as KF, spot as S

n_words = int(sys.argv[1]) if len(sys.argv) > 1 else 3_000_000
C = int(sys.argv[2]) if len(sys.argv) > 2 else 100
parts = int(sys.argv[3]) if len(sys.argv) > 3 else 4
FORGET = (3, 4, 5)

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts, n_words)
train = np.asarray(train, dtype=np.int32)
dev = FA.device()
threads = FA.use_cores()
sym = torch.from_numpy(train).to(dev)
counts = np.bincount(train, minlength=len(words))
ok = True


def same(name, a, b):
    global ok
    good = all((x is None and y is None) or (x is not None and y is not None and x.shape == y.shape and bool((x == y).all())) for x, y in zip(a, b)) and len(a) == len(b)
    ok &= good
    print("  %-34s %s" % (name, "the same" if good else "DIFFERENT"), flush=True)


t0 = time.time()
w0 = FA.Words(sym)
t1 = time.time()
w1 = FA.Words(sym, parts=parts, piece=max(1000, n_words // 3))
t2 = time.time()
print("one sort %.1f s, %d heaps %.1f s" % (t1 - t0, parts, t2 - t1), flush=True)
for n in sorted(w0.lv):
    same("runs of %d words" % n, w0.lv[n], w1.lv[n])
same("counts of counts", [torch.from_numpy(w0.nk)], [torch.from_numpy(w1.nk)])
same("single words", w0.single, w1.single)
co = KF.Company(sym, counts, words, seed=0)
kind, end, _ = co.learn(C, threads, log=lambda *a: None)
tk = torch.from_numpy(kind.astype(np.int32)).to(dev)
CC = int(kind.max()) + 1
g0, g1 = w0.sums(tk), w1.sums(tk)
for n in sorted(g0.lv):
    same("sums over a kind, %d words" % n, g0.lv[n], g1.lv[n])
same("sums, no context", [torch.from_numpy(g0.usum)], [torch.from_numpy(g1.usum)])
is_end = FA.ends(kind, words, CC)
is_end_t = torch.from_numpy(is_end).to(dev)
ks = tk[sym.long()]
K0 = FA.Kinds(ks, is_end_t, 2 * CC)
K1 = FA.Kinds(ks, is_end_t, 2 * CC, piece=max(1000, n_words // 3 + 17))
for lev in sorted(K0.gram):
    same("kinds, level %d" % lev, K0.gram[lev], K1.gram[lev])
for lev in sorted(K0.ctx):
    same("kinds' contexts, level %d" % lev, K0.ctx[lev], K1.ctx[lev])
same("kinds' counts of counts", [torch.from_numpy(K0.nk)], [torch.from_numpy(K1.nk)])
del w1, g1, K1

# tables to the host a range of keys at a time: the same arrays as the one sort and pack
for name, blocks, width in (("word table to the host in ranges", [w0.lv[n] for n in sorted(w0.lv)], 5),
                            ("sums' table to the host in ranges", [g0.lv[n] for n in sorted(g0.lv)], 4),
                            ("kinds' table to the host in ranges", [(k, c, None, None, None, None) for k, c in K0.gram.values()] + [(k, None, t, a1, a2, a3) for k, t, a1, a2, a3 in K0.ctx.values()], 5)):
    k0, f0 = FA.pack(*FA.merge(blocks, width))
    keep, FA.RANGE = FA.RANGE, max(1000, sum(len(b[0]) for b in blocks) // 7)
    k1, f1 = FA.merge_pack(blocks, width)
    FA.RANGE = keep
    same(name, [torch.from_numpy(k0.view(np.int64))] + [torch.from_numpy(x) for x in f0], [torch.from_numpy(k1.view(np.int64))] + [torch.from_numpy(x) for x in f1])

# forgetting: the full table with the switch against the table that leaves the runs out
t0 = time.time()
w2 = FA.Words(sym, parts=parts, forget=FORGET, piece=max(1000, n_words // 3))
print("%d heaps, forgetting runs of %s words seen once: %.1f s | entries %d of %d (%.0f%%)" % (
    parts, FORGET, time.time() - t0, w2.keys, w0.keys, 100.0 * w2.keys / w0.keys), flush=True)
g2 = w2.sums(tk)
print("  sums over a kind: entries %d of %d (%.0f%%)" % (g2.keys, g0.keys, 100.0 * g2.keys / g0.keys))
W0, W2 = w0.table(), w2.table()
W0.nk = W0.nk.copy()
for n in FORGET:
    W0.nk[n, 5] = 1
Kt = K0.table()
m0 = FA.counter(words, counts, kind, W0, g0.table(), Kt, is_end, end)
m2 = FA.counter(words, counts, kind, W2, g2.table(), Kt, is_end, end)
hs = FA.held_spans(len(held))
a = FA.score_all(m0, held, hs)[1:]
b = FA.score_all(m2, held, hs)[1:]
gap = float(np.abs(a - b).max())
ok &= gap < 1e-9
print("  held-out text, %d words: %.4f and %.4f bits per word, largest gap on one word %.3g" % (len(a), -a.mean(), -b.mean(), gap), flush=True)
sp0 = S.Spotter(m0, T=16, parts=3, bits=8, kbits=8)
sp2 = S.Spotter(m2, T=16, parts=3, bits=8, kbits=8)
B0 = sp0.word_bases(train, 1, len(train), 37, True, threads=threads)
B2 = sp2.word_bases(train, 1, len(train), 37, True, threads=threads)
gaps = [float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()) for x, y in zip(B0, B2)]
ok &= max(gaps) < 1e-6
print("  the word part's shares with each sighting left out, %d places: largest gaps %.3g, %.3g, %.3g" % (len(B0[1]), *gaps), flush=True)
B0 = sp0.word_bases(held, 1, len(held), 5, False, threads=threads)
B2 = sp2.word_bases(held, 1, len(held), 5, False, threads=threads)
gaps = [float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()) for x, y in zip(B0, B2)]
ok &= max(gaps) < 1e-6
print("  the same on held-out text, nothing left out: largest gaps %.3g, %.3g, %.3g" % tuple(gaps), flush=True)
print("ALL THE SAME" if ok else "NOT THE SAME")
