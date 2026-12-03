"""The layout that keeps nothing per word (spot_card.Lay2): the same guesses as Lay?

    python tests/lay_same.py [words] [kinds]

Checked: the chain's guess for every kind, with and without the sighting left out, over the whole
counted text and over its first part; on text that was not counted (held-out), against the host's
scorer; and one pass of the joint learner with each layout (32-bit text, sentence starts by search).
"""
import sys, os
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fast as FA, kinds_fast as KF, spot as S, spot_card as SC

n_words = int(sys.argv[1]) if len(sys.argv) > 1 else 3_000_000
C = int(sys.argv[2]) if len(sys.argv) > 2 else 100
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts, n_words)
train = np.asarray(train, dtype=np.int32)
held = np.asarray(held, dtype=np.int32)
dev = FA.device()
threads = FA.use_cores()
sym = torch.from_numpy(train).to(dev)
counts = np.bincount(train, minlength=len(words))
w = FA.Words(sym)
co = KF.Company(sym, counts, words, seed=0)
kind, end, _ = co.learn(C, threads, log=lambda *a: None)
tk = torch.from_numpy(kind.astype(np.int32)).to(dev)
CC = int(kind.max()) + 1
is_end = FA.ends(kind, words, CC)
is_end_t = torch.from_numpy(is_end).to(dev)
ks = tk[sym.long()]
K = FA.Kinds(ks, is_end_t, 2 * CC)
ok = True

old = SC.Lay(K, ks, is_end_t, CC, real=torch.float64)
new = SC.Lay2(K, is_end_t, CC, real=torch.float64).read(ks)
half = n_words // 2 + 12345
for name, lay, idx in (("the whole text", new, torch.arange(0, len(train), 41, device=dev)),
                       ("its first part", SC.Lay2(K, is_end_t, CC, real=torch.float64).read(ks[:half]), torch.arange(0, half, 23, device=dev))):
    for loo in (True, False):
        gap = 0.0
        for a in range(0, len(idx), 20000):
            x, y = old.base(idx[a:a + 20000], loo), lay.base(idx[a:a + 20000], loo)
            gap = max(gap, float((x - y).abs().max()))
        ok &= gap < 1e-12
        print("  guesses for all kinds at %d places of %s, %s: largest gap %.3g" % (
            len(idx), name, "one sighting left out" if loo else "nothing left out", gap), flush=True)

# text that was not counted: against the host's scorer (the counter's own chain)
m = FA.counter(words, counts, kind, w.table(), w.sums(tk).table(), K.table(), is_end, end)
hk = tk[torch.from_numpy(held).to(dev).long()]
lay_h = SC.Lay2(K, is_end_t, CC, real=torch.float64).read(hk)
seg = held[:60001]
parts = np.empty((len(seg) - 1, 2))
m.score_ids(seg, parts)
idx = torch.arange(1, len(seg), device=dev)
p = lay_h.base(idx, False)
mine = torch.log2(p[torch.arange(len(idx), device=dev), hk[idx].long()]).cpu().numpy()      # the scorer speaks in bits
lo = 64                                             # the host's scorer starts its first words without the text before them
gap = float(np.abs(mine[lo:] - parts[lo:, 0]).max())
ok &= gap < 1e-9
print("  held-out text, %d words, the kind that came: largest gap to the host's scorer %.3g (sums to %.6f..%.6f)" % (
    len(idx) - lo, gap, float(p.sum(1).min()), float(p.sum(1).max())), flush=True)

# one pass of the joint learner with each layout
sp = S.Spotter(m, T=16, parts=3, a0=1.0, bits=8, kbits=8)
sent_np = S.sentence_starts(train, sp.is_end, starts[starts < len(train)])
places = torch.arange(1, len(train), 29, device=dev)
bases = sp.word_bases(train, 1, len(train), 29, True, threads=threads)
slot = torch.from_numpy(sp.slot.astype(np.int64)).to(dev)
old32 = SC.Lay(K, ks, is_end_t, CC)
new32 = SC.Lay2(K, is_end_t, CC).read(ks)
res = []
for lay, s_, sent in ((old32, sym.long(), torch.from_numpy(sent_np).to(dev)), (new32, sym, SC.Starts(sent_np, dev))):
    net, wh, st = SC.learn_both(lay, s_, sent, places, bases, slot, hidden=32, T=16, batch=4096)
    res.append((st, float(net.W.double().abs().sum()), float(wh.W.double().abs().sum()), float(net.U.double().abs().sum())))
    print("  learner: %d words, kind %.6f to %.6f bits, word %.6f to %.6f | weights %.6f %.6f %.6f" % (*st, *res[-1][1:]), flush=True)
same = all(abs(a - b) < 1e-4 * max(1.0, abs(a)) for a, b in zip(res[0][0] + res[0][1:], res[1][0] + res[1][1:]))
ok &= same
print("  the two learners: %s" % ("the same" if same else "DIFFERENT"))
print("ALL THE SAME" if ok else "NOT THE SAME")
