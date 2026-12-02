"""spot_card.py against spot.py, on the processor: the chain's guess, the rows, and what a pass learns.

    python tests/card_same.py [every Nth word, default 4] [batch, default 8192] [step, default 0.05]
"""
import sys, os, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, fast as FA, spot as S, spot_card as SC

step = int(sys.argv[1]) if len(sys.argv) > 1 else 4
batch = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
lr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
warm = int(sys.argv[4]) if len(sys.argv) > 4 else 256
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
m = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
C = m.C
sp = S.Spotter(m, parts=2, a0=1.0, bits=8)             # the word part is not used here: keep its table small
sp.acck = np.zeros((1, 1), dtype=np.float32)            # the step history lives on the device here
check = os.environ.get("CARD_CHECK", "1") == "1"
train = np.asarray(train, dtype=np.int32)
ks_np = m.kind[train].astype(np.int32)
sent_np = S.sentence_starts(train, sp.is_end, starts)
dev = FA.device()
ks = torch.from_numpy(ks_np).to(dev)
is_end = torch.from_numpy(m.is_end).to(dev)
t0 = time.time()
K = FA.Kinds(ks, is_end, 2 * C)
t1 = time.time()
lay = SC.Lay(K, ks, is_end, C, real=torch.float64)
print("counted the kinds in %.1f s, laid out in %.1f s | followers after 3 kinds %d, after 4 kinds %d" % (t1 - t0, time.time() - t1, *lay.followers), flush=True)

sym_t = torch.from_numpy(train).to(dev).long()
sent_t = torch.from_numpy(sent_np).to(dev)
mask = sp.Wk.shape[0] - 1
if check:
    # 1. the chain's guess for all kinds, with and without the sighting left out
    X = m.stack(ks_np)
    lists = S.Lists(m, X, ks_np)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.integers(1, len(train), 4000))
    out, cold, aff = np.zeros(C), np.zeros(8, dtype=np.int64), np.zeros(8, dtype=np.bool_)
    gap = 0.0
    for loo in (True, False):
        mine = lay.base(torch.from_numpy(idx).to(dev), loo).cpu().numpy()
        for q, i in enumerate(idx):
            S.kinds_all_fast(*lists.t()[:-1], X[i], i, F.RW, C, out, ks_np[i] if loo else -1, cold, aff)
            gap = max(gap, float(np.abs(out - mine[q]).max()))
    print("chain's guess for all kinds at %d words, both ways: largest gap %.2e" % (len(idx), gap), flush=True)

    # 2. the rows
    sym_t = torch.from_numpy(train).to(dev).long()
    sent_t = torch.from_numpy(sent_np).to(dev)
    mask = sp.Wk.shape[0] - 1
    flat, per = SC.rows(sym_t, lay.ks, sent_t, torch.from_numpy(idx).to(dev), mask, sp.D, sp.ksee, sp.maxw)
    flat, per = flat.cpu().numpy(), per.cpu().numpy()
    ends = np.cumsum(per)
    rows = np.zeros(S.MAXF, dtype=np.int64)
    bad = 0
    for q, i in enumerate(idx):
        nf = S.features(train, ks_np, sent_np[i], i, 0, sp.D, np.uint64(mask), rows, sp.ksee, sp.maxw, sp.coarse)
        bad += not np.array_equal(np.sort(rows[:nf]), np.sort(flat[ends[q] - per[q]:ends[q]]))
    print("rows: %d of %d words differ | %.1f rows per word" % (bad, len(idx), per.mean()), flush=True)
    del lists, X

del lay

# 3. a pass
lay = SC.Lay(K, ks, is_end, C, real=torch.float32)
places = torch.arange(1, len(train), step, device=dev)
t0 = time.time(); p0 = time.process_time()
W, A, st = SC.learn(lay, sym_t, sent_t, places, lr=lr, a0=1.0, kbits=20, batch=batch, warm=warm, D=sp.D, see=sp.ksee, maxw=sp.maxw, log=print)
print("pass over %d words, batches of %d, step %g: %.0f s by the clock, %.0f s of processor time | kind %.4f to %.4f bits as it learned" % (
    st[0], batch, lr, time.time() - t0, time.process_time() - p0, st[1], st[2]), flush=True)
del A, lay, K, sym_t, sent_t, ks, places
sp.Wk[:] = W.cpu().numpy()
del W
import tests.many as M_
print("held-out text: %.4f bits per word by the counter, %.6f with the kind part learned in batches | sum of the weights %.6f, of their sizes %.3f" % (
    -M_.held_logs(m, held).mean(), -sp.held_logs(held).mean(), float(sp.Wk.sum()), float(np.abs(sp.Wk).sum())), flush=True)
