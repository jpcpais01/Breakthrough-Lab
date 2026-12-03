"""Both parts of the spotter learned in batches, with or without a shared hidden layer, on the processor.

    python tests/deep2.py [quarters of the text, 4 = one pass] [hidden units, 0 = rows alone] [top words per kind] [exam 0/1] [kind part 0/1] [batch]

Kind part: chain's guess x exp(rows + U relu(vectors)); word part: counter's share x exp(rows + Uw[kind] relu(vectors)).
Rules and line: DEVLOG.md, "The word part with the hidden layer".
"""
import sys, os, time, math, json
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pod"))
import data as D, fold as F, fast as FA, spot as S, spot_card as SC
import spot_pod as P

quarters = int(sys.argv[1]) if len(sys.argv) > 1 else 4
H = int(sys.argv[2]) if len(sys.argv) > 2 else 128
T = int(sys.argv[3]) if len(sys.argv) > 3 else 64
do_exam = int(sys.argv[4]) if len(sys.argv) > 4 else 0
kind_part = bool(int(sys.argv[5])) if len(sys.argv) > 5 else True
batch = int(sys.argv[6]) if len(sys.argv) > 6 else 2048
word_hidden = bool(int(sys.argv[7])) if len(sys.argv) > 7 else True
STEP = 4
LR = float(os.environ.get("LR", "0.05"))           # step of the rows' weights
A0 = float(os.environ.get("A0", "1.0"))            # floor of their step history
TAG = os.environ.get("TAG", "")
LRW = float(os.environ.get("LRW", "0")) or None     # a step of its own for the word part
HLR = float(os.environ.get("HLR", "0.002"))         # step of the hidden layer (Adam)
DBACK = int(os.environ.get("DBACK", "8"))            # places back that get rows of their own
SEE = int(os.environ.get("SEE", "15"))             # which rows (spot_card.rows): 15 = as until now, +16 +32 = the sentence's first places

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
m = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
C = m.C
sp = S.Spotter(m, T=T, parts=3, a0=1.0, bits=8, kbits=8)          # its own weight tables are not used here
sp.see = sp.ksee = SEE
sp.D = DBACK
train = np.asarray(train, dtype=np.int32)
ks_np = m.kind[train].astype(np.int32)
sent_np = S.sentence_starts(train, sp.is_end, starts)
dev = FA.device()
ks = torch.from_numpy(ks_np).to(dev)
is_end = torch.from_numpy(m.is_end).to(dev)
K = FA.Kinds(ks, is_end, 2 * C)
lay = SC.Lay(K, ks, is_end, C)
del K
sym_t = torch.from_numpy(train).to(dev).long()
sent_t = torch.from_numpy(sent_np).to(dev)
slot_t = torch.from_numpy(sp.slot.astype(np.int64)).to(dev)
net = wh = None
n = len(train)
print("%d hidden units (%s), %d top words per kind, kind part %s, batches of %d, step %g, floor %g" % (H, "both parts" if word_hidden else "kind part only", T, "on" if kind_part else "off", batch, LR, A0), flush=True)


def kinds_fn(sym, sent):
    if not kind_part:
        parts = np.empty((len(sym) - 1, 2))
        m.score_ids(np.asarray(sym, dtype=np.int32), parts)
        return parts[:, 0]
    return SC.kinds_deep(net, sp, sym, sent)


def held_bits(chunk=20_000):
    h = np.asarray(held, dtype=np.int32)
    sent_all = S.sentence_starts(h, sp.is_end)
    base, mine = [], []
    for s in range(0, len(h) - 1, chunk):
        a = max(0, s - 64)
        seg = h[a:s + chunk + 1]
        sent = np.maximum(sent_all[a:s + chunk + 1] - a, 0)
        parts = np.empty((len(seg) - 1, 2))
        m.score_ids(seg, parts)
        q = kinds_fn(seg, sent) + SC.within_deep(net, wh, sp, seg, sent)
        skip = len(seg) - 1 - min(chunk, len(h) - 1 - s)
        base.append(parts[skip:].sum(1)); mine.append(q[skip:])
    return -np.concatenate(base).mean(), -np.concatenate(mine).mean()


t_base = t_learn = 0.0
for q in range(quarters):
    t0 = time.time()
    bases = sp.word_bases(train, 1 + (q % STEP), n, STEP, True, threads=4)
    t1 = time.time()
    places = torch.arange(1 + (q % STEP), n, STEP, device=dev)
    net, wh, st = SC.learn_both(lay, sym_t, sent_t, places, bases, slot_t, net=net, wh=wh, hidden=H, T=T, lr=LR, a0=A0, batch=batch, kind_part=kind_part, word_hidden=word_hidden, lr_w=LRW, see=SEE, lr2=HLR, D=DBACK)
    t2 = time.time()
    del bases
    t_base += t1 - t0; t_learn += t2 - t1
    hb = held_bits() if (q == quarters - 1 or os.environ.get("EVERY", "0") == "1") else (float("nan"), float("nan"))
    print("quarter %d: %d words | counter's shares looked up in %.0f s, learned in %.0f s by the clock | kind %.4f to %.4f bits, word inside its kind %.4f to %.4f as it learned | held-out %.4f by the counter, %.4f with it" % (
        q + 1, st[0], t1 - t0, t2 - t1, st[1], st[2], st[3], st[4], hb[0], hb[1]), flush=True)
if do_exam:
    names, sizes, base, mine = SC.exam_logs(sp, "dev", kinds_fn, within_fn=lambda sym, sent, bases: SC.within_deep(net, wh, sp, sym, sent, bases))
    r0, r1 = P.right([base], names, sizes), P.right([mine], names, sizes)
    print("open half: %.2f by the counter, %.2f with it (%+.2f)" % (100 * r0["MEAN"], 100 * r1["MEAN"], 100 * (r1["MEAN"] - r0["MEAN"])))
    moved = sorted((100 * (r1[f] - r0[f]), f) for f in names)
    print("   most lost: " + ", ".join("%s %+.1f" % (f, d) for d, f in moved[:6]))
    print("   most gained: " + ", ".join("%s %+.1f" % (f, d) for d, f in moved[-10:]))
    json.dump({"hidden": H, "T": T, "quarters": quarters, "kind_part": kind_part, "batch": batch, "lr": LR, "a0": A0, "lr_word": LRW, "hidden_lr": HLR, "see": SEE, "places_back": DBACK, "seconds_shares": t_base, "seconds_learning": t_learn, "held": list(hb),
               "open_half": [100 * r0["MEAN"], 100 * r1["MEAN"]], "families": {f: [100 * r0[f], 100 * r1[f]] for f in names}},
              open(os.path.join(F.HERE, "runs", "deep2_%d_%d_%d_%d%d%s.json" % (H, T, quarters, int(kind_part), int(word_hidden), TAG)), "w"), indent=1)
