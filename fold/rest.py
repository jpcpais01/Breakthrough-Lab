"""Count the floor, learn only the rest. Exploration 2 after the Fold verdict (see DEVLOG.md).

The kinds model (counting, about a minute) guesses the next kind from the last four kinds.
A small network sees the last 12 kinds of the sentence and adds a correction to the
logarithm of that guess. It is trained by gradient descent on text the kinds model did not
count, and starts at zero correction: at step 0 the whole model is exactly kinds only.

    python rest.py --minutes 10 --half dev --tag r1
"""
import os
import sys
import json
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D                                  # noqa: E402
import fold as F                                  # noqa: E402
import far as FA                                  # noqa: E402
import probe as PR                                # noqa: E402


@njit(cache=True)
def contexts(ks, is_end, start, end, step, none, out):
    """out[j, c] = the kind c + 1 words before word start + j * step. The end mark of the sentence
    before is shown; everything before it is `none`."""
    ctx = out.shape[1]
    j = 0
    for i in range(start, end, step):
        stop = False
        for c in range(ctx):
            p = i - 1 - c
            if stop or p < 0:
                out[j, c] = none
            else:
                out[j, c] = ks[p]
                if is_end[ks[p]]:
                    stop = True
        j += 1


@njit(cache=True)
def registers(ks, is_end, grp, G, start, end, step, none, out):
    """Look-up by kind of thing instead of by distance. For word start + j * step and each coarse
    group g of kinds: out[j, g] = the first kind of group g in the sentence so far,
    out[j, G + g] = the latest one (`none` if the group has not come yet)."""
    j = 0
    for i in range(start, end, step):
        for c in range(2 * G):
            out[j, c] = none
        p = i - 1
        n = 0
        while p >= 0 and n < 60 and not is_end[ks[p]]:
            g = grp[ks[p]]
            if out[j, G + g] == none:
                out[j, G + g] = ks[p]
            out[j, g] = ks[p]
            p -= 1
            n += 1
        j += 1


class Net(nn.Module):
    def __init__(self, C, ctx=12, d=32, hidden=512, layers=1, drop=0.0, reg=0, dr=16):
        super().__init__()
        self.drop = nn.Dropout(drop)
        self.emb = nn.Embedding(C + 1, d)
        self.reg = reg                                       # 2 * the number of coarse groups, or 0
        if reg:
            self.emb2 = nn.Embedding(C + 1, dr)
        dims = [ctx * d + reg * dr] + [hidden] * layers
        self.mid = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.out = nn.Linear(hidden, C)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, r=None):
        h = self.emb(x).flatten(1)
        if self.reg:
            h = torch.cat([h, self.emb2(r).flatten(1)], 1)
        for l in self.mid:
            h = self.drop(torch.relu(l(h)))
        return self.out(h)


class Rest:
    """A Fold model whose guess of the next kind is corrected by the network."""

    def __init__(self, model, net, ctx, grp=None):
        self.m, self.net, self.ctx = model, net.eval(), ctx
        self.grp = model.gmap[1] if grp is None else grp     # the coarse groups the network was trained with
        self.ids = model.ids

    def kind_logs(self, sym):
        m = self.m
        sym = np.asarray(sym, dtype=np.int32)
        ks = m.kind[sym].astype(np.int32)
        n = len(sym) - 1
        out = np.empty(n)
        X = m.stack(ks)
        for s in range(0, n, 20000):
            e = min(n, s + 20000)
            base = np.empty((e - s, m.C), dtype=np.float32)
            FA.base_dists(*m.KT(), X, *m.VW(), m.lam, m.C, m.mode, 1 + s, 1 + e, 1, base)
            cx = np.empty((e - s, self.ctx), dtype=np.int16)
            contexts(ks, m.is_end, 1 + s, 1 + e, 1, m.C, cx)
            rg = None
            if self.net.reg:
                rg = np.empty((e - s, self.net.reg), dtype=np.int16)
                registers(ks, m.is_end, self.grp, self.net.reg // 2, 1 + s, 1 + e, 1, m.C, rg)
                rg = torch.from_numpy(rg).long()
            with torch.no_grad():
                lp = torch.log_softmax(torch.log(torch.from_numpy(base).clamp_min(1e-30)) + self.net(torch.from_numpy(cx).long(), rg), 1)
            out[s:e] = lp[torch.arange(e - s), torch.from_numpy(ks[1 + s:1 + e].astype(np.int64))].numpy() / math.log(2)
        return out

    def score_ids(self, sym, parts=None):
        if parts is None:
            parts = np.empty((len(sym) - 1, 2))
        self.m.score_ids(sym, parts)
        parts[:, 0] = self.kind_logs(sym)
        return parts.sum(1)

    def score_words(self, toks):
        return self.score_ids(self.ids(toks))


def prepare(train, words, C=400, every=1, log=print):
    """The kinds model counted on the first half of the text, and the logarithm of its guesses
    at every `every`-th word of the second half (kept as 16-bit numbers)."""
    import shutil
    t0 = time.time()
    n = len(train)
    half = n // 2
    src = os.path.join(D.DATA, "kinds_%d_%d.npy" % (n, C))          # the half model must use the same kinds
    dst = os.path.join(D.DATA, "kinds_%d_%d.npy" % (half, C))
    if os.path.exists(src) and not os.path.exists(dst):
        shutil.copy(src, dst)
    A = F.Fold(train[:half], words, C=C, rules=None, log=lambda *a: None)
    ks = A.kind[train].astype(np.int32)
    X = A.stack(ks)
    npos = len(range(half, n, every))
    cache = os.path.join(D.DATA, "guesses_%d_%d_%d.npy" % (n, C, every))    # a 4 GB file, kept between experiments
    if os.path.exists(cache):
        base = np.load(cache)
        log("  the kinds model's guesses at %d places, read from disk (computing them takes about 180 s); %.0f s" % (npos, time.time() - t0))
        return A, ks, base, half
    base = np.empty((npos, A.C), dtype=np.float16)
    buf = np.empty((100000, A.C), dtype=np.float32)
    for s in range(0, npos, 100000):
        e = min(npos, s + 100000)
        FA.base_dists(*A.KT(), X, *A.VW(), A.lam, A.C, A.mode, half + s * every, half + e * every, every, buf[:e - s])
        base[s:e] = np.log(np.maximum(buf[:e - s], 1e-30))
    log("  the kinds model's guesses at %d places of the half it did not count; %.0f s" % (npos, time.time() - t0))
    if os.environ.get("KEEP_GUESSES"):
        np.save(cache, base)
    return A, ks, base, half


def train_net(A, ks, base, half, every, minutes, ctx=12, d=32, hidden=512, layers=1, lr=1e-3, batch=512, drop=0.2, decay=0.05,
              sib=1.0, reg=False, seed=0, log=print):
    """Train on three places in four of the cached guesses; the fourth is only watched, and the
    network that guessed the watched places best is the one kept."""
    torch.manual_seed(seed)
    t0 = time.time()
    n = len(base)
    cx = np.empty((n, ctx), dtype=np.int16)
    contexts(ks, A.is_end, half, half + n * every, every, A.C, cx)
    y = torch.from_numpy(ks[half:half + n * every:every].astype(np.int64))
    cx = torch.from_numpy(cx)
    G = int(A.gmap[1, :A.C].max()) + 1
    rg = None
    if reg:
        rg = np.empty((n, 2 * G), dtype=np.int16)
        registers(ks, A.is_end, A.gmap[1], G, half, half + n * every, every, A.C, rg)
        rg = torch.from_numpy(rg)
    R_ = (lambda j: rg[j].long()) if reg else (lambda j: None)
    B = torch.from_numpy(base)
    idx = torch.arange(n)
    fit = idx[idx % 4 != 0]
    val = idx[idx % 4 == 0][:80000]
    net = Net(A.C, ctx, d, hidden, layers, drop, 2 * G if reg else 0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    lossf = nn.CrossEntropyLoss()
    # siblings: the kinds of one coarse group (64 groups, from company). The choice of the group and
    # the choice of the kind inside the group add up to the usual loss; `sib` weighs the second.
    grp = torch.from_numpy(A.gmap[1, :A.C].astype(np.int64))
    member = torch.zeros(A.C, int(grp.max()) + 1)
    member[torch.arange(A.C), grp] = 1.0

    def weighted(logits, t):
        lp = torch.log_softmax(logits, 1)
        lk = lp.gather(1, t[:, None])[:, 0]
        lg = torch.log((lp.exp() @ member).gather(1, grp[t][:, None])[:, 0].clamp_min(1e-30))
        return -(lg + sib * (lk - lg)).mean()

    def watched():
        net.eval()
        tot = 0.0
        with torch.no_grad():
            for s in range(0, len(val), 4096):
                j = val[s:s + 4096]
                tot += nn.functional.cross_entropy(B[j].float() + net(cx[j].long(), R_(j)), y[j], reduction="sum").item()
        net.train()
        return tot / len(val) / math.log(2)

    b0 = watched()
    log("  step 0: %.4f bits per kind on watched places (this is kinds only)" % b0)
    budget = minutes * 60
    pts = [{"step": 0, "seconds": 0.0, "watched": b0}]
    best = (b0, {k: v.clone() for k, v in net.state_dict().items()}, 0)
    step, run, k, nxt = 0, 0.0, 0, 30.0
    perm = fit[torch.randperm(len(fit))]
    pos = 0
    while True:
        el = time.time() - t0
        if el >= budget:
            break
        for g in opt.param_groups:
            g["lr"] = lr * (0.5 * (1 + math.cos(math.pi * min(1.0, el / budget))) * 0.98 + 0.02)
        if pos + batch > len(perm):
            perm = fit[torch.randperm(len(fit))]
            pos = 0
        j = perm[pos:pos + batch]
        pos += batch
        if sib == 1.0:
            loss = lossf(B[j].float() + net(cx[j].long(), R_(j)), y[j])
        else:
            loss = weighted(B[j].float() + net(cx[j].long(), R_(j)), y[j])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run += loss.item()
        k += 1
        step += 1
        if el >= nxt or time.time() - t0 >= budget:
            w = watched()
            pts.append({"step": step, "seconds": el, "watched": w, "train": run / k / math.log(2), "passes": step * batch / len(fit)})
            log("  %4.0f s, step %d (%.2f passes): train %.4f, watched %.4f bits per kind" % (el, step, step * batch / len(fit), run / k / math.log(2), w))
            if w < best[0]:
                best = (w, {k_: v.clone() for k_, v in net.state_dict().items()}, step)
            run, k = 0.0, 0
            nxt += 30.0
    net.load_state_dict(best[1])
    log("  kept: the network of step %d, watched %.4f bits per kind (kinds only %.4f)" % (best[2], best[0], b0))
    return net, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=int, default=400)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--decay", type=float, default=0.05)
    ap.add_argument("--sib", type=float, default=1.0, help="weight of the choice between sibling kinds (1 = the usual loss)")
    ap.add_argument("--reg", type=int, default=0, help="1: also show, per coarse group of kinds, the first and the latest kind of the sentence")
    ap.add_argument("--ctx", type=int, default=12)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--half", default="none", choices=("dev", "test", "both", "none"))
    ap.add_argument("--tag", default="r1")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts)
    t0 = time.time()
    A, ks, base, half = prepare(train, words, a.C, a.every)
    t_prep = time.time() - t0
    net, pts = train_net(A, ks, base, half, a.every, a.minutes, a.ctx, a.d, a.hidden, a.layers, a.lr, a.batch, a.drop, a.decay, a.sib, bool(a.reg))
    t_all = time.time() - t0
    torch.save(net.state_dict(), os.path.join(HERE, "runs", "rest_%s.pt" % a.tag))
    grp = A.gmap[1].copy()
    del A, base
    model = F.Fold(train, words, C=a.C, rules=None, log=lambda *a: None)
    rest = Rest(model, net, a.ctx, grp)
    res = {"tag": a.tag, "args": vars(a), "points": pts, "seconds_prepare": t_prep, "seconds": t_all,
           "parameters": sum(p.numel() for p in net.parameters())}
    h2 = held[len(held) // 2:]
    res["kind_bits_kinds_only"] = float(-model.kind_logs(h2).mean())
    res["kind_bits"] = float(-rest.kind_logs(h2).mean())
    res["held_bits_per_word"] = F.held_bits(rest, held)
    res["probe"] = PR.run(rest, train, words)
    print(PR.line(res["probe"]), flush=True)
    print("held-out text: %.3f bits per word; bits per kind %.4f (kinds alone %.4f); %d weights; %.0f s in all" % (
        res["held_bits_per_word"], res["kind_bits"], res["kind_bits_kinds_only"], res["parameters"], t_all), flush=True)
    from tests.frames import gaps
    gaps(rest, train, words, per=100)
    for half_ in {"dev": ("dev",), "test": ("test",), "both": ("dev", "test"), "none": ()}[a.half]:
        t1 = time.time()
        res["blimp_" + half_] = F.blimp(rest, half_)
        print("BLiMP %s mean %.4f (%.0f s)" % (half_, res["blimp_" + half_]["MEAN"], time.time() - t1), flush=True)
    json.dump(res, open(os.path.join(HERE, "runs", "rest_%s.json" % a.tag), "w"), indent=1)


if __name__ == "__main__":
    main()
