"""Sorting words into kinds, as fast as it goes: the rule of kinds.py, with everything that is
a sort or a matrix product done in torch (a graphics card when there is one) and the search
for each word's best kind on all processor cores (kinds.sweep_all).

What several counters with different numbers of kinds share is worked out once (Company):
who stands next to whom, the picture of every word from its neighbours, the endings.

    python kinds_fast.py WORDS KINDS[,KINDS...]      # bits of company and seconds
"""
import os
import sys
import time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kinds as KD                                # noqa: E402

FEW = 64                                          # kinds tried for each word in the first sweeps (kinds.candidates)
LATE = 16                                         # and in the later ones, when few words still move
EARLY = 2
SWEEPS = 16


class Company:
    """Everything about the text that does not depend on the number of kinds."""

    def __init__(self, sym, counts, words, minc=10, ctx=2000, dim=64, seed=0):
        """sym: the text as word ids, on the device. counts: sightings of every spelling."""
        dev = sym.device
        self.dev = dev
        self.sym = sym
        self.words = words
        V = len(counts)
        self.counts = counts
        self.order = np.argsort(-counts, kind="stable")
        nk = self.n_known = int((counts >= minc).sum())
        n = self.n = nk + 1                        # the known words and one bucket for all rare ones
        m = np.full(V, nk, dtype=np.int64)
        m[self.order[:nk]] = np.arange(nk)
        self.m = torch.from_numpy(m).to(dev)
        t = self.m[sym.long()]
        key, cnt = torch.unique(t[:-1] * n + t[1:], return_counts=True)
        del t
        self.rows = key // n                       # pair (row, col): word `col` right after word `row`
        self.cols = key % n
        self.cnt = cnt.float()
        # the same pairs listed by first word and by second word, for the sweeps on the cores
        self.sp = self.starts(self.rows)
        self.si = self.cols.int().cpu().numpy()
        self.sc = cnt.double().cpu().numpy()
        k2, perm = torch.sort(self.cols * n + self.rows)
        self.pp = self.starts(k2 // n)
        self.pi = (k2 % n).int().cpu().numpy()
        self.pc = cnt[perm].double().cpu().numpy()
        del k2, perm, key
        self.seed = seed
        self.Z = self.picture(ctx, dim, seed)
        self.rare_setup()

    def starts(self, rows):
        sp = np.zeros(self.n + 1, dtype=np.int64)
        sp[1:] = torch.cumsum(torch.bincount(rows, minlength=self.n), 0).cpu().numpy()
        return sp

    def picture(self, ctx, dim, seed):
        """Every known word as 64 numbers: which of the 2000 commonest words stand after it
        and before it (shares, square roots), squeezed by a singular value decomposition."""
        n, dev = self.n, self.dev
        ctx = min(ctx, n)
        X = torch.zeros((n, 2 * ctx), device=dev)
        a = self.cols < ctx
        X[self.rows[a], self.cols[a]] = self.cnt[a]
        b = self.rows < ctx
        X[self.cols[b], ctx + self.rows[b]] = self.cnt[b]
        X /= X.sum(1, keepdim=True).clamp(min=1.0)
        X.sqrt_()
        torch.manual_seed(seed)
        U, S, _ = torch.svd_lowrank(X, q=dim + 8, niter=4)
        Z = (U * S)[:, :dim]
        return Z / (Z.norm(dim=1, keepdim=True) + 1e-12)

    def first_guess(self, C, singles, seed=0, rounds=50):
        """The commonest words each alone; the rest grouped by their pictures (k-means)."""
        nk = self.n_known
        Z = self.Z[singles:nk]
        k = C - singles - 1
        g = torch.Generator(device="cpu").manual_seed(seed)
        # spread-out starting centres: each next one far from those chosen (k-means++)
        first = int(torch.randint(len(Z), (1,), generator=g))
        cen = torch.empty((k, Z.shape[1]), device=Z.device)
        cen[0] = Z[first]
        d = ((Z - cen[0]) ** 2).sum(1)
        for j in range(1, k):
            pick = int(torch.multinomial((d / d.sum()).cpu().double(), 1, generator=g))
            cen[j] = Z[pick]
            d = torch.minimum(d, ((Z - cen[j]) ** 2).sum(1))
        for _ in range(rounds):
            lab = torch.cdist(Z, cen).argmin(1)
            tot = torch.zeros_like(cen).index_add_(0, lab, Z)
            num = torch.bincount(lab, minlength=k).unsqueeze(1)
            cen = torch.where(num > 0, tot / num.clamp(min=1), cen)
        lab = torch.cdist(Z, cen).argmin(1)
        kind = np.zeros(self.n, dtype=np.int32)
        kind[:singles] = np.arange(singles)
        kind[singles:nk] = singles + lab.cpu().numpy()
        kind[nk] = C - 1
        return kind

    def candidates(self, kind, C, Nc, Nl, Nr, K):
        """kinds.candidates: the K likeliest kinds of every word, by two matrix products."""
        dev = self.dev
        kt = torch.from_numpy(kind).to(dev).long()
        A = torch.zeros((self.n, C), device=dev).index_put_((self.rows, kt[self.cols]), self.cnt, accumulate=True)
        B = torch.zeros((self.n, C), device=dev).index_put_((self.cols, kt[self.rows]), self.cnt, accumulate=True)
        L = torch.log(torch.from_numpy(Nc).to(dev).float() + 1.0)
        S = A @ L.T
        S += B @ L
        S -= torch.outer(A.sum(1), torch.log(torch.from_numpy(Nl).to(dev).float() + 1.0))
        S -= torch.outer(B.sum(1), torch.log(torch.from_numpy(Nr).to(dev).float() + 1.0))
        S[:, C - 1] = -float("inf")
        return torch.topk(S, K, dim=1).indices.int().cpu().numpy()

    # ---- rare words: their endings, and the kinds before and after them

    def rare_setup(self, lo=1, hi=400):
        words, counts = self.words, self.counts
        known = self.order[:self.n_known]
        feat = {}
        wf_w, wf_f = [], []                        # (known word, ending) pairs of the less common known words
        teach = np.nonzero((counts[known] >= lo) & (counts[known] <= hi))[0]
        for j in teach:
            for e in KD.endings(words[known[j]]):
                i = feat.get(e)
                if i is None:
                    i = feat[e] = len(feat)
                wf_w.append(j)
                wf_f.append(i)
        self.feat = feat
        self.teach = teach
        self.wf_w = np.array(wf_w, dtype=np.int64)
        self.wf_f = np.array(wf_f, dtype=np.int64)
        # every rare spelling: which endings it has, shortest first (the order in which they smooth one another)
        is_rare = np.ones(len(counts), dtype=np.bool_)
        is_rare[known] = False
        self.rare = np.nonzero(is_rare)[0]
        seen = {}
        eid = np.empty(len(self.rare), dtype=np.int64)
        rows = []
        for j, w in enumerate(self.rare):
            es = tuple(KD.endings(words[w]))
            i = seen.get(es)
            if i is None:
                i = seen[es] = len(rows)
                r = [feat.get(e, -1) for e in reversed(es)]
                rows.append(r + [-1] * (7 - len(r)))
            eid[j] = i
        self.eid = eid
        self.F = np.array(rows, dtype=np.int64).reshape(-1, 7)

    def endings_table(self, kind_known, Ck):
        """T[ending, kind] = how many of the less common known words with that ending are of that kind."""
        T = np.zeros((len(self.feat), Ck))
        np.add.at(T, (self.wf_f, kind_known[self.wf_w]), 1.0)
        base = np.bincount(kind_known[self.teach], minlength=Ck).astype(np.float64)
        return T, (base + 0.01) / (base.sum() + 0.01 * Ck)

    def rare_kinds(self, full, kind_known, Nc, C, rows=200_000):
        """kinds.rare_kinds: the kind of every rare spelling from its endings and its neighbours."""
        dev = self.dev
        Ck = C - 1
        T, base = self.endings_table(kind_known, Ck)
        # what the endings say, for every different set of endings (kinds.Endings.logp)
        Td = torch.from_numpy(T).to(dev)
        tn = Td.sum(1)
        based = torch.from_numpy(base).to(dev)
        Fd = torch.from_numpy(self.F).to(dev)
        Eend = torch.empty((len(self.F), Ck), dtype=torch.float64, device=dev)
        for s in range(0, len(self.F), rows):
            e = min(len(self.F), s + rows)
            P = based.repeat(e - s, 1)
            for j in range(7):
                f = Fd[s:e, j]
                has = f >= 0
                fh = f[has]
                P[has] = (Td[fh] + 4.0 * P[has]) / (tn[fh] + 4.0)[:, None]
            Eend[s:e] = torch.log(P)
        del Td, P
        R = len(self.rare)
        if R:
            ft = torch.from_numpy(full).to(dev).long()
            rid = torch.full((len(full),), -1, dtype=torch.int64, device=dev)
            rid[torch.from_numpy(self.rare).to(dev)] = torch.arange(R, device=dev)
            kt = ft[self.sym.long()]
            pos = (kt[1:-1] < 0).nonzero().squeeze(1) + 1
            r = rid[self.sym[pos].long()]
            a = kt[pos - 1]
            b = kt[pos + 1]
            del kt, pos
            N = Nc[:Ck, :Ck]
            logR = torch.from_numpy(np.log((N + 0.5) / (N.sum(1, keepdims=True) + 0.5 * Ck))).to(dev)
            logL = torch.from_numpy(np.log((N.T + 0.5) / (N.sum(0)[:, None] + 0.5 * Ck))).to(dev)
            eid = torch.from_numpy(self.eid).to(dev)
            out = torch.empty(R, dtype=torch.int64, device=dev)
            one = torch.ones(1, dtype=torch.float64, device=dev)
            for s in range(0, R, rows):
                e = min(R, s + rows)
                before = torch.zeros((e - s, Ck), dtype=torch.float64, device=dev)
                sel = (r >= s) & (r < e) & (a >= 0)
                before.index_put_((r[sel] - s, a[sel]), one, accumulate=True)
                after = torch.zeros((e - s, Ck), dtype=torch.float64, device=dev)
                sel = (r >= s) & (r < e) & (b >= 0)
                after.index_put_((r[sel] - s, b[sel]), one, accumulate=True)
                lp = Eend[eid[s:e]] + 0.5 * (before @ logL.T + after @ logR.T)       # neighbours of one word are not independent: half weight
                out[s:e] = lp.argmax(1)
            full[self.rare] = out.cpu().numpy()
        end = object.__new__(KD.Endings)           # the same rule, kept for words the text never showed
        end.C = Ck
        end.tab = {e: T[i] for e, i in self.feat.items()}
        end.base = base
        return end

    # ---- the whole thing for one number of kinds

    def learn(self, C, threads, singles=None, log=print):
        """Returns kind (one per spelling), the endings rule, and what was measured."""
        t0 = time.time()
        if singles is None:
            singles = (3 * C) // 8
        nk = self.n_known
        kind = self.first_guess(C, singles, seed=self.seed)
        Nc = KD.class_tables(kind, C, self.sp, self.si, self.sc)
        Nl = Nc.sum(1).copy()
        Nr = Nc.sum(0).copy()
        N = Nc.sum()
        bits = lambda: float((KD.objective(Nc) + KD.xlogx(N)) / N / np.log(2))       # noqa: E731
        info = {"known": nk, "first_guess_bits": bits(), "sweeps": []}
        log("  %d kinds, first guess: %.4f bits of company per word, %.1f s" % (C, info["first_guess_bits"], time.time() - t0))
        for s in range(SWEEPS):
            cand = self.candidates(kind, C, Nc, Nl, Nr, LATE if s >= EARLY else FEW)
            moved = KD.sweep_all(kind, C, self.sp, self.si, self.sc, self.pp, self.pi, self.pc, Nc, Nl, Nr, nk, cand, threads)
            info["sweeps"].append({"moved": int(moved), "bits": bits()})
            if moved < nk // 200:
                break
        log("  %d kinds, %d sweeps: %.4f bits, %.1f s" % (C, len(info["sweeps"]), info["sweeps"][-1]["bits"], time.time() - t0))
        full = np.full(len(self.counts), -1, dtype=np.int32)
        full[self.order[:nk]] = kind[:nk]
        end = self.rare_kinds(full, kind[:nk], Nc, C)
        info["seconds"] = time.time() - t0
        info["C"] = C - 1
        log("  %d kinds for all %d spellings, %.1f s" % (C, len(full), info["seconds"]))
        return full, end, info


if __name__ == "__main__":
    import data as D
    import fast as FA
    threads = FA.use_cores()
    n = int(sys.argv[1])
    Cs = [int(x) for x in sys.argv[2].split(",")]
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts, n)
    dev = FA.device()
    t0 = time.time()
    sym = torch.from_numpy(train.astype(np.int32)).to(dev)
    co = Company(sym, np.bincount(train, minlength=len(words)), words)
    print("who stands next to whom, pictures, endings: %.1f s (%d known words, %d pairs)" % (time.time() - t0, co.n_known, len(co.si)), flush=True)
    for C in Cs:
        co.learn(C, threads)
    print("in all %.1f s" % (time.time() - t0))
