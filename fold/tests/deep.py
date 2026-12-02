"""A hidden layer next to the spotter's rows (kind part only), learned in batches, on the processor.

    python tests/deep.py [every Nth word] [passes] [hidden units] [step of the hidden layer] [batch] [exam 0/1] [linear 0/1]

P(kind | sentence so far) = chain's guess x exp(linear rows + U relu(sum of the rows' vectors)), rescaled.
The linear rows are the spotter's kind part as in spot_card.py; the vectors and U are new.
Rules and line: DEVLOG.md, "A hidden layer".
"""
import sys, os, time, math
import numpy as np
import torch
import torch.nn.functional as TF
from numba import njit
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, fast as FA, spot as S, spot_card as SC

step = int(sys.argv[1]) if len(sys.argv) > 1 else 4
passes = int(sys.argv[2]) if len(sys.argv) > 2 else 1
H = int(sys.argv[3]) if len(sys.argv) > 3 else 128
lr2 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.002
batch = int(sys.argv[5]) if len(sys.argv) > 5 else 2048
do_exam = int(sys.argv[6]) if len(sys.argv) > 6 else 0
linear = int(sys.argv[7]) if len(sys.argv) > 7 else 1
EB = 20                                            # 2^EB rows of vectors
torch.manual_seed(0)


@njit(cache=True)
def chain_all(keys, cnt, tot, n1, n2, n3, nk, X, off, gran, gmap, lens, C, out):
    """The chain's guess for every kind at every word but the first of a text (nothing left out)."""
    cold = np.zeros(8, dtype=np.int64)
    aff = np.zeros(8, dtype=np.bool_)
    for i in range(1, X.shape[0]):
        S.kinds_all(keys, cnt, tot, n1, n2, n3, nk, X[i], off, gran, gmap, lens, C, out[i - 1], -1, cold, aff)


fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
m = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
C = m.C
sp = S.Spotter(m, parts=2, a0=1.0, bits=8, kbits=8)
train = np.asarray(train, dtype=np.int32)
ks_np = m.kind[train].astype(np.int32)
sent_np = S.sentence_starts(train, sp.is_end, starts)
dev = FA.device()
ks = torch.from_numpy(ks_np).to(dev)
is_end = torch.from_numpy(m.is_end).to(dev)
K = FA.Kinds(ks, is_end, 2 * C)
lay = SC.Lay(K, ks, is_end, C, real=torch.float32)
del K
sym_t = torch.from_numpy(train).to(dev).long()
sent_t = torch.from_numpy(sent_np).to(dev)
KB = 20
mask = (1 << KB) - 1
emask = (1 << EB) - 1
W = torch.zeros((1 << KB, C)) if linear else None
A = torch.full((1 << KB, C), 1.0) if linear else None
E = torch.nn.EmbeddingBag(1 << EB, H, mode="sum", sparse=True)
torch.nn.init.normal_(E.weight, std=0.05)
b1 = torch.zeros(H, requires_grad=True)
U = torch.zeros((C, H), requires_grad=True)
opt_e = torch.optim.SparseAdam(list(E.parameters()), lr=lr2)
opt_u = torch.optim.Adam([U, b1], lr=lr2)


def forward(p, flat, per):
    """log of the rescaled guess for every kind, [words, C]; also the linear part's rows for its step."""
    offs = torch.cumsum(per, 0) - per
    f = (TF.relu(E(flat & emask, offs) + b1)) @ U.T
    if linear:
        f = f + TF.embedding_bag(flat, W, offs, mode="sum")
    return torch.log_softmax(torch.log(p.clamp(min=1e-30)) + f.clamp(-30.0, 30.0), 1)


def learn_pass(places, lr=0.05):
    st = np.zeros(3)
    t0 = time.time()
    for at in range(0, len(places), batch):
        idx = places[at:at + batch]
        B = len(idx)
        ar = torch.arange(B)
        k = lay.ks[idx]
        p = lay.base(idx, True)
        flat, per = SC.rows(sym_t, lay.ks, sent_t, idx, mask, sp.D, sp.ksee, sp.maxw)
        lq = forward(p, flat, per)
        loss = -lq[ar, k].sum()
        opt_e.zero_grad(); opt_u.zero_grad()
        (loss / B).backward()
        opt_e.step(); opt_u.step()
        st += (B, float(-torch.log2(p[ar, k].clamp(min=1e-30)).sum()), float(loss) / math.log(2))
        if linear:
            with torch.no_grad():
                q = torch.exp(lq)
                q[ar, k] -= 1.0
                uniq, inv = torch.unique(flat, return_inverse=True)
                M = torch.sparse_coo_tensor(torch.stack([inv, torch.repeat_interleave(ar, per)]), torch.ones(len(flat)), (len(uniq), B)).coalesce()
                a = A[uniq] + torch.sparse.mm(M, q * q)
                A[uniq] = a
                W[uniq] -= lr * torch.sparse.mm(M, q) / torch.sqrt(a + 1e-12)
    return st, time.time() - t0


def kind_logs(sym, sent=None):
    """log2 P(kind | sentence so far) for sym[1:], by the model above (nothing learned)."""
    sym = np.asarray(sym, dtype=np.int32)
    k = m.kind[sym].astype(np.int32)
    X = m.stack(k)
    pk = np.zeros((len(sym) - 1, C))
    chain_all(m.K.keys, m.K.cnt, m.K.tot, m.K.n1, m.K.n2, m.K.n3, m.knk[0], X, m.off[0], m.gran[0], m.gmap, m.lens[0, :m.nlev[0]], C, pk)
    if sent is None:
        sent = np.ones(len(sym), dtype=np.int64)
    idx = torch.arange(1, len(sym))
    kt = torch.from_numpy(k).long()
    with torch.no_grad():
        flat, per = SC.rows(torch.from_numpy(sym).long(), kt, torch.from_numpy(np.asarray(sent, dtype=np.int64)), idx, mask, sp.D, sp.ksee, sp.maxw)
        lq = forward(torch.from_numpy(pk).float(), flat, per)
        mine = lq[torch.arange(len(idx)), kt[1:]].numpy() / math.log(2)
    return np.log2(np.maximum(pk[np.arange(len(idx)), k[1:]], 1e-300)), mine


def held_bits(chunk=20_000):
    h = np.asarray(held, dtype=np.int32)
    sent_all = S.sentence_starts(h, sp.is_end)
    base, mine, within = [], [], []
    for s in range(0, len(h) - 1, chunk):
        a = max(0, s - 64)
        seg = h[a:s + chunk + 1]
        parts = np.empty((len(seg) - 1, 2))
        m.score_ids(seg, parts)
        b, q = kind_logs(seg, np.maximum(sent_all[a:s + chunk + 1] - a, 0))
        skip = len(seg) - 1 - min(chunk, len(h) - 1 - s)
        base.append(b[skip:]); mine.append(q[skip:]); within.append(parts[skip:, 1])
    base, mine, within = np.concatenate(base), np.concatenate(mine), np.concatenate(within)
    return -(base + within).mean(), -(mine + within).mean()


def exam():
    fam = {}
    for name, pairs in D.blimp_pairs("dev").items():
        ok = np.zeros(2)
        for g, b in pairs:
            tot = []
            for sent in (g, b):
                sym = m.ids(["."] + sent)
                parts = np.empty((len(sym) - 1, 2))
                m.score_ids(np.asarray(sym, dtype=np.int32), parts)
                _, q = kind_logs(sym)
                tot.append((parts.sum(), q.sum() + parts[:, 1].sum()))
            ok += (tot[0][0] > tot[1][0], tot[0][1] > tot[1][1])
        fam[name] = ok / len(pairs)
    return fam


print("%d hidden units, step %g, batches of %d, every %s word, linear rows %s" % (H, lr2, batch, "" if step == 1 else "%dth" % step, "on" if linear else "off"), flush=True)
total = 0.0
for ps in range(passes):
    places = torch.arange(1 + (ps % step), len(train), step)
    st, secs = learn_pass(places)
    total += secs
    hb = held_bits()
    print("pass %d: %d words, %.0f s by the clock | kind %.4f to %.4f bits as it learned | held-out text %.4f bits per word by the counter, %.4f with it" % (
        ps + 1, st[0], secs, st[1] / st[0], st[2] / st[0], hb[0], hb[1]), flush=True)
if do_exam:
    fam = exam()
    mean = np.mean(list(fam.values()), axis=0)
    print("open half, kind part only: %.2f by the counter, %.2f with it (%+.2f)" % (100 * mean[0], 100 * mean[1], 100 * (mean[1] - mean[0])))
    for f in sorted(fam):
        if "adj" in f or "agreement" in f or "npi" in f or "ellipsis" in f:
            print("   %-50s %5.1f -> %5.1f" % (f, 100 * fam[f][0], 100 * fam[f][1]))
    import json
    json.dump({"hidden": H, "step": step, "passes": passes, "lr": lr2, "batch": batch, "linear": linear, "seconds": total, "held": list(hb),
               "open_half": [100 * float(x) for x in mean], "families": {f: [100 * float(x) for x in fam[f]] for f in fam}},
              open(os.path.join(F.HERE, "runs", "deep_%d_%d_%d.json" % (H, step, passes)), "w"), indent=1)
