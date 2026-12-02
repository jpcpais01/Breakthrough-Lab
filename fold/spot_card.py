"""The spotter's kind part on the card: the same model as spot.py, learned a batch of words at a time.

spot.py steps the weights after every word, one word at a time on a core. Here the chain's guess for
all kinds, the rows and the weights are worked out for thousands of words at once (torch; the card if
there is one, the processor otherwise), and the weights are stepped once per batch. The rows are the
rows of spot.features, so the weights learned here are scored by spot.Spotter as its own.

    lay = Lay(K, ks, is_end, C)                 # K: fast.Kinds of the text, ks: the kind of every word
    W, stats = learn(lay, sym, sent, places)    # weights [rows, C] and (words, bits by the chain, bits as it learned)

Checked against spot.py by tests/card_same.py. Rules and line: DEVLOG.md.
"""
import os, sys, time, math
import numpy as np
import torch
import torch.nn.functional as TF
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kn                                          # noqa: E402
import fast as FA                                  # noqa: E402
import spot as S                                   # noqa: E402

M1, M2, SIGN, LOW31 = FA.M1, FA.M2, FA.SIGN, FA.LOW31
MASK64 = (1 << 64) - 1


def row_of(typ, d, x, mask):
    """spot.row_of with k = 0, for a whole tensor of x."""
    h = ((typ * 64 + d + int(kn.M1)) * int(kn.M2)) & MASK64
    h ^= h >> 33
    h = FA.step(torch.full_like(x, FA.s64(h)), x)
    h = FA.step(h, torch.zeros_like(x))
    return h & mask


class Lay:
    """The chain's counts laid out so that its guess for all kinds comes for a batch of words at once:
    plain arrays after 0, 1 and 2 kinds, and after 3 and 4 kinds the list of the kinds that did follow
    (as spot.Lists; here made on the device from fast.Kinds)."""

    def __init__(self, K, ks, is_end, C, real=torch.float32):
        dev = ks.device
        self.C, self.N, self.real, self.dev = C, len(ks), real, dev
        none = 2 * C
        v = FA.Views(ks, is_end, none, K.salt)
        self.ks = v.ks
        self.nk = K.nk
        self.d = [tuple(float(x) for x in kn._discounts(K.nk, lev + 1)) for lev in range(5)]
        pos = torch.arange(self.N, device=dev)
        cc = torch.full_like(pos, C)
        a1 = torch.where(pos - 1 >= v.floor, v.ks[(pos - 1).clamp(min=0)], cc)      # the item one back; C = no word there
        a2 = torch.where(pos - 2 >= v.floor, v.ks[(pos - 2).clamp(min=0)], cc)
        self.a1 = a1.int()
        self.j2 = (a2 * (C + 1) + a1).int()
        del a1, a2, cc
        kk = torch.arange(C, device=dev)
        items = torch.cat([kk, torch.tensor([none], device=dev)])
        s64 = FA.s64

        def grams(lev, ck):                        # counts of every kind after each context key in ck
            keys, cnt = K.gram[lev]
            want = FA.with_kind(ck.reshape(-1, 1).expand(-1, C), kk.reshape(1, -1)) ^ SIGN
            i, ok = FA.look(keys, want.reshape(-1))
            return torch.where(ok, cnt[i], torch.zeros_like(cnt[i])).reshape(-1, C).int()

        def stats(lev, ck):                        # total, seen once, twice, more of each context key
            keys, tot, n1, n2, n3 = K.ctx[lev]
            i, ok = FA.look(keys, ck ^ SIGN)
            z = torch.zeros_like(tot[i])
            return torch.stack([torch.where(ok, x[i], z) for x in (tot, n1, n2, n3)], 1).to(real)

        h0 = torch.full((1,), s64(int(kn.M2)), dtype=torch.int64, device=dev)
        self.c0 = grams(0, h0)[0]
        h1 = FA.fix0(FA.step(torch.full_like(items, s64(2 * int(kn.M2))), items))
        self.c1, self.s1 = grams(1, h1), stats(1, h1)
        ha = FA.step(torch.full_like(items, s64(3 * int(kn.M2))), items)
        h2 = FA.fix0(FA.step(ha.reshape(-1, 1).expand(-1, C + 1), items.reshape(1, -1))).reshape(-1)
        self.c2, self.s2 = grams(2, h2), stats(2, h2)
        dead = (self.s1[:, 0] == 0)
        self.c1[dead] = 0
        dead = (self.s2[:, 0] == 0)
        self.c2[dead] = 0
        del h1, ha, h2, dead
        self.far = []
        for lev in (3, 4):
            ck = v.view(lev, pos)
            uk, inv = torch.unique(ck, return_inverse=True)
            del ck
            st = stats(lev, uk)
            up, pinv = torch.unique(inv * C + v.ks, return_inverse=True)
            u = torch.div(up, C, rounding_mode="floor")
            fk = up - u * C
            del up
            keys, cnt = K.gram[lev]
            i, ok = FA.look(keys, FA.with_kind(uk[u], fk) ^ SIGN)
            fc = torch.where(ok, cnt[i], torch.zeros_like(cnt[i])).int()
            off = torch.zeros(len(uk) + 1, dtype=torch.int64, device=dev)
            off[1:] = torch.cumsum(torch.bincount(u, minlength=len(uk)), 0)
            self.far.append((inv.int(), off, fk.int(), fc, st, fc[pinv]))
            del uk, inv, pinv, u, i, ok
        self.followers = [len(f[2]) for f in self.far]

    def base(self, idx, loo=True):
        """The chain's guess for every kind at the words idx (spot.kinds_all_fast, a batch at once).
        loo: with the sighting at each of those words left out of the counts."""
        C, real = self.C, self.real
        B = len(idx)
        ar = torch.arange(B, device=self.dev)
        k = self.ks[idx]
        a1 = self.a1[idx].long()
        j2 = self.j2[idx].long()
        u = [self.far[0][0][idx].long(), self.far[1][0][idx].long()]
        cold = [self.c0[k], self.c1[a1, k], self.c2[j2, k], self.far[0][5][idx], self.far[1][5][idx]]
        aff = [None] * 5
        a = torch.ones(B, dtype=torch.bool, device=self.dev)
        for lev in range(4, -1, -1):
            aff[lev] = a
            a = a & (cold[lev] == 1)
        out = torch.full((B, C), 1.0 / C, dtype=real, device=self.dev)
        alive = torch.ones(B, dtype=torch.bool, device=self.dev)
        for lev in range(5):
            if lev == 0:
                s = torch.tensor([float(self.nk[0, q]) for q in range(4)], dtype=real, device=self.dev).expand(B, 4)
            elif lev == 1:
                s = self.s1[a1]
            elif lev == 2:
                s = self.s2[j2]
            else:
                s = self.far[lev - 3][4][u[lev - 3]]
            t, b1, b2, b3 = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
            alive = alive & (t > 0)
            if loo:
                on, c = aff[lev], cold[lev]
                t = t - on.to(real)
                b1 = b1 - (on & (c == 1)).to(real) + (on & (c == 2)).to(real)
                b2 = b2 - (on & (c == 2)).to(real) + (on & (c == 3)).to(real)
                b3 = b3 - (on & (c == 3)).to(real)
                alive = alive & (t > 0)
            d1, d2, d3 = self.d[lev]
            gamma = d1 * b1 + d2 * b2 + d3 * b3
            tt = torch.where(alive, t, torch.ones_like(t))
            if lev <= 2:
                c = (self.c0.reshape(1, C).expand(B, C) if lev == 0 else (self.c1[a1] if lev == 1 else self.c2[j2])).to(real)
                if loo:
                    c[ar, k] -= aff[lev].to(real)
                disc = torch.where(c <= 0, torch.zeros_like(c), torch.where(c == 1, torch.full_like(c, d1),
                                   torch.where(c == 2, torch.full_like(c, d2), torch.full_like(c, d3))))
                new = ((c - disc).clamp(min=0) + gamma.reshape(-1, 1) * out) / tt.reshape(-1, 1)
            else:
                _, off, fk, fc, _, _ = self.far[lev - 3]
                uu = u[lev - 3]
                new = out * (gamma / tt).reshape(-1, 1)
                lo = off[uu]
                n = off[uu + 1] - lo
                b = torch.repeat_interleave(ar, n)
                first = torch.cumsum(n, 0) - n
                j = lo[b] + torch.arange(len(b), device=self.dev) - first[b]
                kf = fk[j].long()
                c = fc[j].to(real)
                if loo:
                    c = c - (aff[lev][b] & (kf == k[b])).to(real)
                disc = torch.where(c <= 0, torch.zeros_like(c), torch.where(c == 1, torch.full_like(c, d1),
                                   torch.where(c == 2, torch.full_like(c, d2), torch.full_like(c, d3))))
                new.index_put_((b, kf), (c - disc).clamp(min=0) / tt[b], accumulate=True)
            out = torch.where(alive.reshape(-1, 1), new, out)
        return out


def rows(sym, ks, sent, idx, mask, D=8, see=15, maxw=30000):
    """spot.features (bits 1, 2, 4, 8 of see) for the words idx: the rows of all of them in one list,
    and how many belong to each word."""
    cols, valid = [row_of(0, 0, torch.zeros_like(idx), mask)], [torch.ones_like(idx, dtype=torch.bool)]
    s = sent[idx]
    for d in range(1, D + 1):
        j = idx - d
        cols.append(row_of(1, d, torch.zeros_like(idx), mask))        # the sentence began d places back
        valid.append(j == s - 1)
        jj = j.clamp(min=0)
        inside = j >= s
        if see & 1:
            cols.append(row_of(2, d, ks[jj], mask))
            valid.append(inside)
        if see & 2:
            w = sym[jj]
            cols.append(row_of(3, d, w, mask))
            valid.append(inside & (w < maxw))
    back = torch.arange(1, S.MAXH + 1, device=idx.device).reshape(1, -1)
    J = idx.reshape(-1, 1) - back
    ok = J >= s.reshape(-1, 1)
    Jc = J.clamp(min=0)
    for bit, typ, src, top in ((4, 4, ks, None), (8, 5, sym, maxw)):
        if not see & bit:
            continue
        x = torch.where(ok, src[Jc], torch.full_like(J, -1))
        x, _ = torch.sort(x, dim=1)
        first = torch.ones_like(x, dtype=torch.bool)
        first[:, 1:] = x[:, 1:] != x[:, :-1]
        first &= x >= 0
        if top is not None:
            first &= x < top
        for q in range(x.shape[1]):
            cols.append(row_of(typ, 0, x[:, q], mask))
            valid.append(first[:, q])
    R = torch.stack(cols, 1)
    V = torch.stack(valid, 1)
    return R[V], V.sum(1)


def learn(lay, sym, sent, places, lr=0.05, a0=1.0, kbits=20, batch=8192, warm=256, D=8, see=15, maxw=30000, W=None, A=None, log=None):
    """One pass of the kind part over the words at `places` (in text order). Returns the weights,
    their step history, and (words, bits per kind by the chain, bits as it learned).

    Per batch: every weight gets the sum of the pushes of the batch's words, and its step history
    the sum of their squares (so a weight that many words of the batch push the same way moves as
    far as it would have, word by word). The first batches are small (warm, doubling) because the
    weights are furthest off at the start."""
    dev, C, real = lay.dev, lay.C, lay.real
    nrows = 1 << kbits
    mask = nrows - 1
    if W is None:
        W = torch.zeros((nrows, C), dtype=real, device=dev)
        A = torch.full((nrows, C), a0, dtype=real, device=dev)
    sym = sym.long()
    sent = sent.long()
    st = torch.zeros(3, dtype=torch.float64, device=dev)
    at, size, nb = 0, min(warm, batch), 0
    t0 = time.time()
    while at < len(places):
        idx = places[at:at + size]
        at += size
        size = min(batch, size * 2)
        B = len(idx)
        ar = torch.arange(B, device=dev)
        k = lay.ks[idx]
        p = lay.base(idx, True)
        flat, per = rows(sym, lay.ks, sent, idx, mask, D, see, maxw)
        f = TF.embedding_bag(flat, W, torch.cumsum(per, 0) - per, mode="sum")
        q = p * torch.exp(f.clamp(-30.0, 30.0))
        q = q / q.sum(1, keepdim=True)
        st[0] += B
        st[1] -= torch.log2(p[ar, k].clamp(min=1e-30)).sum()
        st[2] -= torch.log2(q[ar, k].clamp(min=1e-30)).sum()
        q[ar, k] -= 1.0                                               # the push on every kind
        uniq, inv = torch.unique(flat, return_inverse=True)
        M = torch.sparse_coo_tensor(torch.stack([inv, torch.repeat_interleave(ar, per)]), torch.ones(len(flat), dtype=real, device=dev),
                                    (len(uniq), B)).coalesce()
        G = torch.sparse.mm(M, q)
        a = A[uniq] + torch.sparse.mm(M, q * q)
        A[uniq] = a
        W[uniq] -= lr * G / torch.sqrt(a + 1e-12)
        nb += 1
        if log is not None and nb % 200 == 0:
            log("   %d words, %.0f s: kind %.4f to %.4f bits" % (int(st[0]), time.time() - t0, float(st[1] / st[0]), float(st[2] / st[0])))
    return W, A, (int(st[0]), float(st[1] / st[0]), float(st[2] / st[0]))


# ---------------------------------------------------------------- a hidden layer next to the rows

class Net:
    """The rows' weights (W, as above) and next to them a hidden layer: every row also has a short
    vector (E); the vectors of the rows present are summed, cut at zero, and U turns the result into
    a push on every kind.  P(kind) = chain's guess x exp(rows' weights + U relu(sum of vectors)), rescaled."""

    def __init__(self, C, hidden, dev, kbits=20, ebits=20, a0=1.0, lr2=0.002, linear=True, real=torch.float32, seed=0):
        torch.manual_seed(seed)
        self.C, self.hidden, self.dev, self.real, self.linear = C, hidden, dev, real, linear
        self.mask, self.emask = (1 << kbits) - 1, (1 << ebits) - 1
        self.W = torch.zeros((1 << kbits, C), dtype=real, device=dev) if linear else None
        self.A = torch.full((1 << kbits, C), a0, dtype=real, device=dev) if linear else None
        self.E = torch.nn.EmbeddingBag(1 << ebits, hidden, mode="sum", sparse=True).to(dev)
        torch.nn.init.normal_(self.E.weight, std=0.05)
        self.b1 = torch.zeros(hidden, dtype=real, device=dev, requires_grad=True)
        self.U = torch.zeros((C, hidden), dtype=real, device=dev, requires_grad=True)
        self.opt_e = torch.optim.SparseAdam(list(self.E.parameters()), lr=lr2)
        self.opt_u = torch.optim.Adam([self.U, self.b1], lr=lr2)

    def log_guess(self, p, flat, per):
        """log of the rescaled guess for every kind, for words whose chain's guess is p and rows flat/per."""
        offs = torch.cumsum(per, 0) - per
        f = TF.relu(self.E(flat & self.emask, offs) + self.b1) @ self.U.T
        if self.linear:
            f = f + TF.embedding_bag(flat, self.W, offs, mode="sum")
        return torch.log_softmax(torch.log(p.clamp(min=1e-30)) + f.clamp(-30.0, 30.0), 1)

    def to_host(self):
        """The same net on the processor, for scoring."""
        net = object.__new__(Net)
        net.__dict__.update(self.__dict__)
        net.dev = torch.device("cpu")
        net.W = self.W.cpu() if self.linear else None
        net.A = None
        net.E = torch.nn.EmbeddingBag.from_pretrained(self.E.weight.detach().cpu(), mode="sum")
        net.b1, net.U = self.b1.detach().cpu(), self.U.detach().cpu()
        net.opt_e = net.opt_u = None
        return net


def learn_deep(lay, sym, sent, places, hidden=128, lr=0.05, lr2=0.002, a0=1.0, batch=2048, D=8, see=15, maxw=30000, net=None, linear=True):
    """One pass of the kind part with a hidden layer (see Net). The rows' weights are stepped as in
    learn; the vectors and U by Adam on the mean of the batch."""
    dev = lay.dev
    if net is None:
        net = Net(lay.C, hidden, dev, a0=a0, lr2=lr2, linear=linear, real=lay.real)
    sym = sym.long()
    sent = sent.long()
    st = torch.zeros(3, dtype=torch.float64, device=dev)
    for at in range(0, len(places), batch):
        idx = places[at:at + batch]
        B = len(idx)
        ar = torch.arange(B, device=dev)
        k = lay.ks[idx]
        p = lay.base(idx, True)
        flat, per = rows(sym, lay.ks, sent, idx, net.mask, D, see, maxw)
        lq = net.log_guess(p, flat, per)
        loss = -lq[ar, k].sum()
        net.opt_e.zero_grad()
        net.opt_u.zero_grad()
        (loss / B).backward()
        net.opt_e.step()
        net.opt_u.step()
        with torch.no_grad():
            st[0] += B
            st[1] -= torch.log2(p[ar, k].clamp(min=1e-30)).sum()
            st[2] += loss.detach() / math.log(2)
            if net.linear:
                q = torch.exp(lq.detach())
                q[ar, k] -= 1.0
                uniq, inv = torch.unique(flat, return_inverse=True)
                M = torch.sparse_coo_tensor(torch.stack([inv, torch.repeat_interleave(ar, per)]), torch.ones(len(flat), dtype=lay.real, device=dev),
                                            (len(uniq), B)).coalesce()
                a = net.A[uniq] + torch.sparse.mm(M, q * q)
                net.A[uniq] = a
                net.W[uniq] -= lr * torch.sparse.mm(M, q) / torch.sqrt(a + 1e-12)
    return net, (int(st[0]), float(st[1] / st[0]), float(st[2] / st[0]))


from numba import njit                             # noqa: E402


@njit(cache=True, nogil=True)
def chain_all(keys, cnt, tot, n1, n2, n3, nk, X, off, gran, gmap, lens, C, out):
    """The chain's guess for every kind at every word but the first of a text (nothing left out)."""
    cold = np.zeros(8, dtype=np.int64)
    aff = np.zeros(8, dtype=np.bool_)
    for i in range(1, X.shape[0]):
        S.kinds_all(keys, cnt, tot, n1, n2, n3, nk, X[i], off, gran, gmap, lens, C, out[i - 1], -1, cold, aff)


def kinds_deep(net, sp, sym, sent):
    """log2 P(kind | sentence so far) for sym[1:] by a Net on the processor: what spot.Spotter.kinds
    gives for the rows alone. sp: the spot.Spotter around the counter (its chain and its settings)."""
    m = sp.m
    sym = np.asarray(sym, dtype=np.int32)
    k = m.kind[sym].astype(np.int32)
    pk = np.zeros((len(sym) - 1, m.C))
    chain_all(m.K.keys, m.K.cnt, m.K.tot, m.K.n1, m.K.n2, m.K.n3, m.knk[0], m.stack(k), m.off[0], m.gran[0], m.gmap, m.lens[0, :m.nlev[0]], m.C, pk)
    idx = torch.arange(1, len(sym))
    kt = torch.from_numpy(k).long()
    with torch.no_grad():
        flat, per = rows(torch.from_numpy(sym).long(), kt, torch.from_numpy(np.asarray(sent, dtype=np.int64)), idx, net.mask, sp.D, sp.ksee, sp.maxw)
        lq = net.log_guess(torch.from_numpy(pk).to(net.real), flat, per)
        return (lq[torch.arange(len(idx)), kt[1:]] / math.log(2)).double().numpy()


def exam_logs(sp, half, kinds_fn=None, chunk=40000):
    """Word-by-word log2 guesses of every exam sentence, by the counter and with the spotter (as
    pod/spot_pod.exam_logs), the kind part worked out for many sentences at once: the sentences are
    laid end to end, each behind its own "." as when scored alone, and kinds_fn(sym, sent) is asked
    once per chunk (default: the spotter's own kind part)."""
    import data as D
    if kinds_fn is None:
        kinds_fn = sp.kinds
    names, sizes, ids = [], [], []
    for name, pairs in D.blimp_pairs(half).items():
        names.append(name)
        sizes.append(len(pairs))
        for g, b in pairs:
            ids.append(np.asarray(sp.m.ids(["."] + g), dtype=np.int32))
            ids.append(np.asarray(sp.m.ids(["."] + b), dtype=np.int32))
    base, mine, wd = [], [], []
    for s in ids:
        parts = np.empty((len(s) - 1, 2))
        sp.m.score_ids(s, parts)
        base.append(parts[:, 0] + parts[:, 1])
        wd.append(sp.within(s, np.ones(len(s), dtype=np.int64)) if sp.parts & 1 else parts[:, 1].copy())
    at = 0
    while at < len(ids):
        j, n = at, 0
        while j < len(ids) and (n == 0 or n + len(ids[j]) <= chunk):
            n += len(ids[j])
            j += 1
        lens = np.array([len(x) for x in ids[at:j]])
        first = np.cumsum(lens) - lens
        kd = kinds_fn(np.concatenate(ids[at:j]), np.repeat(first + 1, lens))
        for q in range(at, j):
            a, L = first[q - at], lens[q - at]
            mine.append(kd[a:a + L - 1] + wd[q])
        at = j
    return names, sizes, base, mine
