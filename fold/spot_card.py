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
import fast as FA                                  # noqa: E402  (it puts kn.py on the path)
import spot as S                                   # noqa: E402
import kn                                          # noqa: E402

M1, M2, SIGN, LOW31 = FA.M1, FA.M2, FA.SIGN, FA.LOW31
MASK64 = (1 << 64) - 1


FIRST = 4                                          # see bits 16, 32: rows for the kind and the word at each of the sentence's first FIRST places
PAIR = 4096                                   # more than any number of kinds: a pair of kinds as one number (see bit 64)


def row_of(typ, d, x, mask, k=None):
    """spot.row_of for a whole tensor of x (k: the kind being chosen from, for the word part's rows; none = 0)."""
    h = ((typ * 64 + d + int(kn.M1)) * int(kn.M2)) & MASK64
    h ^= h >> 33
    h = FA.step(torch.full_like(x, FA.s64(h)), x)
    h = FA.step(h, torch.zeros_like(x) if k is None else k)
    return h & mask


class Lay:
    """The chain's counts laid out so that its guess for all kinds comes for a batch of words at once:
    plain arrays after 0, 1 and 2 kinds, and after 3 and 4 kinds the list of the kinds that did follow
    (as spot.Lists; here made on the device from fast.Kinds)."""

    lazy = False

    def __init__(self, K, ks, is_end, C, real=torch.float32):
        dev = ks.device
        self.C, self.N, self.real, self.dev = C, len(ks), real, dev
        none = 2 * C
        v = FA.Views(ks, is_end, none, K.salt)
        v.ks = v.ks.long()
        self.ks = v.ks
        pos = torch.arange(self.N, device=dev)
        cc = torch.full_like(pos, C)
        a1 = torch.where(pos - 1 >= v.floor, v.ks[(pos - 1).clamp(min=0)], cc)      # the item one back; C = no word there
        a2 = torch.where(pos - 2 >= v.floor, v.ks[(pos - 2).clamp(min=0)], cc)
        self.a1 = a1.int()
        self.j2 = (a2 * (C + 1) + a1).int()
        del a1, a2, cc
        stats = self.plain(K)
        self.far = []
        for lev in (3, 4):
            ck = v.view(lev, pos)
            uk, inv = torch.unique(ck, return_inverse=True)
            del ck
            st = stats(lev, uk)
            # the kinds that followed each of these contexts anywhere in the counted text (ks may be
            # only the first part of it): from the counts themselves, not from the words laid out here
            gck, gk, gc = K.far[lev]
            j, ok = FA.look(uk, gck)
            key, order = torch.sort(j[ok] * C + gk[ok])
            fc = gc[ok][order]
            del j, ok, order
            u = torch.div(key, C, rounding_mode="floor")
            fk = key - u * C
            pinv = torch.searchsorted(key, inv * C + v.ks)
            off = torch.zeros(len(uk) + 1, dtype=torch.int64, device=dev)
            off[1:] = torch.cumsum(torch.bincount(u, minlength=len(uk)), 0)
            self.far.append((inv.int(), off, fk.int(), fc, st, fc[pinv]))
            del uk, inv, pinv, u, key
        self.followers = [len(f[2]) for f in self.far]

    def where(self, idx):
        """For the words idx: their kinds, the items one and two back, where their contexts of 3 and 4
        kinds are among the lists, and how often their own runs of 4 and 5 kinds were counted."""
        return (self.ks[idx], self.a1[idx].long(), self.j2[idx].long(),
                [self.far[0][0][idx].long(), self.far[1][0][idx].long()], [self.far[0][5][idx], self.far[1][5][idx]])

    def plain(self, K):
        """The arrays after 0, 1 and 2 kinds, and the discounts. Returns the look-up of a context's totals."""
        C, real, dev = self.C, self.real, self.dev
        none = 2 * C
        self.nk = K.nk
        self.d = [tuple(float(x) for x in kn._discounts(K.nk, lev + 1)) for lev in range(5)]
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
        return stats

    def base(self, idx, loo=True):
        """The chain's guess for every kind at the words idx (spot.kinds_all_fast, a batch at once).
        loo: with the sighting at each of those words left out of the counts."""
        C, real = self.C, self.real
        B = len(idx)
        ar = torch.arange(B, device=self.dev)
        k, a1, j2, u, own = self.where(idx)
        cold = [self.c0[k], self.c1[a1, k], self.c2[j2, k], own[0], own[1]]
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
                off, fk, fc = self.far[lev - 3][1:4]
                uu = u[lev - 3]
                new = out * (gamma / tt).reshape(-1, 1)
                lo = off[uu]
                n = off[uu + 1] - lo
                b = torch.repeat_interleave(ar, n)
                first = torch.cumsum(n, 0) - n
                j = lo[b] + torch.arange(len(b), device=self.dev) - first[b]
                kf = fk[j] - uu[b] * C if self.lazy else fk[j].long()      # lazy: the list holds context * C + kind
                c = fc[j].to(real)
                if loo:
                    c = c - (aff[lev][b] & (kf == k[b])).to(real)
                disc = torch.where(c <= 0, torch.zeros_like(c), torch.where(c == 1, torch.full_like(c, d1),
                                   torch.where(c == 2, torch.full_like(c, d2), torch.full_like(c, d3))))
                new.index_put_((b, kf), (c - disc).clamp(min=0) / tt[b], accumulate=True)
            out = torch.where(alive.reshape(-1, 1), new, out)
        return out


class Lay2(Lay):
    """The same guesses as Lay with nothing kept per word of the text that is read: where a word's
    contexts are among the counts is looked up when its batch comes (a search in the contexts in
    order). So the text read can be of any length, and it need not be the counted text (loo=False
    then: a context that was never counted is simply not there)."""
    lazy = True

    def __init__(self, K, is_end, C, real=torch.float32):
        dev = is_end.device
        self.C, self.real, self.dev = C, real, dev
        self.none, self.salt, self.is_end = 2 * C, K.salt, is_end
        self.plain(K)
        self.far = []
        for lev in (3, 4):
            keys, tot, n1, n2, n3 = K.ctx[lev]      # the contexts in order (as key ^ SIGN)
            nc = len(keys)
            st = torch.zeros((nc + 1, 4), dtype=real, device=dev)      # row nc: a context that is not there
            for q, x in enumerate((tot, n1, n2, n3)):
                st[:nc, q] = x
            gck, gk, gc = K.far[lev]
            j, ok = FA.look(keys, gck ^ SIGN)
            assert bool(ok.all())
            cnt = torch.bincount(j, minlength=nc)
            key, order = torch.sort(j * C + gk)
            del j, ok
            fc = gc[order]
            del order
            off = torch.zeros(nc + 2, dtype=torch.int64, device=dev)
            off[1:nc + 1] = torch.cumsum(cnt, 0)
            off[nc + 1] = off[nc]
            self.far.append((keys, off, key, fc, st))
        self.followers = [len(f[2]) for f in self.far]

    def read(self, ks, piece=50_000_000):
        """ks: the kind of every word of the text to be read, on the device."""
        self.ks, self.N = ks, len(ks)
        self.ends = torch.cat([self.is_end[ks[a:a + piece].long()].nonzero().squeeze(1) + a for a in range(0, len(ks), piece)])
        if len(self.ends) == 0:                     # no sentence end in the text: everything back to its first word is in sight
            self.ends = torch.zeros(1, dtype=torch.int64, device=ks.device)
        return self

    def where(self, idx):
        C, ks = self.C, self.ks
        k = ks[idx].long()
        r = torch.searchsorted(self.ends, idx)      # sentence ends before each word; the last one is the farthest word in sight
        lo = torch.where(r > 0, self.ends[(r - 1).clamp(min=0)], torch.zeros_like(idx))
        back = [torch.where(idx - j >= lo, ks[(idx - j).clamp(min=0)].long(), torch.full_like(idx, -1)) for j in (1, 2, 3, 4)]
        a1 = torch.where(back[0] >= 0, back[0], torch.full_like(idx, C))
        a2 = torch.where(back[1] >= 0, back[1], torch.full_like(idx, C))
        u, own = [], []
        for lev in (3, 4):
            h = torch.full_like(idx, FA.s64((lev + 1 + self.salt) * int(kn.M2)))
            for j in range(lev, 0, -1):
                h = FA.step(h, torch.where(back[j - 1] >= 0, back[j - 1], torch.full_like(idx, self.none)))
            keys, _, key, fc, _ = self.far[lev - 3]
            i, ok = FA.look(keys, FA.fix0(h) ^ SIGN)
            uu = torch.where(ok, i, torch.full_like(i, len(keys)))
            want = uu * C + k
            q = torch.searchsorted(key, want).clamp_(max=len(key) - 1)
            own.append(torch.where(ok & (key[q] == want), fc[q], torch.zeros_like(fc[q])))
            u.append(uu)
        return k, a1, a2 * (C + 1) + a1, u, own


class Starts:
    """Where the sentence of each word began, without an array as long as the text: the places
    where sentences begin, in order, and a search. sent: spot.sentence_starts of the text."""

    def __init__(self, sent, dev):
        sent = np.asarray(sent)
        new = np.ones(len(sent), dtype=bool)
        new[1:] = sent[1:] != sent[:-1]
        self.b = torch.from_numpy(sent[new].astype(np.int64)).to(dev)

    def __getitem__(self, idx):
        return self.b[torch.searchsorted(self.b, idx, right=True) - 1]


def rows(sym, ks, sent, idx, mask, D=8, see=15, maxw=30000, k=None):
    """spot.features (bits 1, 2, 4, 8 of see) for the words idx: the rows of all of them in one list,
    and how many belong to each word. k: the kind of each of those words, for the word part's rows."""
    cols, valid = [row_of(0, 0, torch.zeros_like(idx), mask, k)], [torch.ones_like(idx, dtype=torch.bool)]
    s = sent[idx]
    for d in range(1, D + 1):
        j = idx - d
        cols.append(row_of(1, d, torch.zeros_like(idx), mask, k))     # the sentence began d places back
        valid.append(j == s - 1)
        jj = j.clamp(min=0)
        inside = j >= s
        if see & 1:
            cols.append(row_of(2, d, ks[jj], mask, k))
            valid.append(inside)
        if see & 2:
            w = sym[jj]
            cols.append(row_of(3, d, w, mask, k))
            valid.append(inside & (w < maxw))
    if see & 64:                                    # the kind just before together with the kind d places back (d = 2..D)
        k1 = ks[(idx - 1).clamp(min=0)].long()
        for d in range(2, D + 1):
            j = idx - d
            cols.append(row_of(8, d, k1 * PAIR + ks[j.clamp(min=0)].long(), mask, k))
            valid.append(j >= s)
    for j in range(FIRST if see & 48 else 0):      # what stands at the sentence's own first places (wherever the word is)
        p = s + j
        before = p < idx
        pc = torch.minimum(p, idx)
        if see & 16:
            cols.append(row_of(6, j, ks[pc], mask, k))
            valid.append(before)
        if see & 32:
            w = sym[pc]
            cols.append(row_of(7, j, w, mask, k))
            valid.append(before & (w < maxw))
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
            cols.append(row_of(typ, 0, x[:, q].clamp(min=0), mask, k))
            valid.append(first[:, q])
    R = torch.stack(cols, 1)
    V = torch.stack(valid, 1)
    return R[V], V.sum(1)


_H0 = {}


def _col_hash(typs, ds, dev):
    """The first hashing step of row_of (type and distance) for a list of columns, as one tensor."""
    key = (tuple(typs), tuple(ds), str(dev))
    if key not in _H0:
        hs = []
        for typ, d in zip(typs, ds):
            h = ((typ * 64 + d + int(kn.M1)) * int(kn.M2)) & MASK64
            hs.append(FA.s64(h ^ (h >> 33)))
        _H0[key] = torch.tensor(hs, dtype=torch.int64, device=dev)
    return _H0[key]


def rows2(sym, ks, sent, idx, masks, D=8, see=15, maxws=(30000,), kinds=(None,)):
    """rows for the same words under several settings at once (the kind part's rows and the word
    part's differ only in the last hashing step, the table size and the rarest word that gets a row):
    one (rows, rows per word) per entry of masks / maxws / kinds. The same rows as `rows`, with a few
    large tensor steps instead of some hundred small ones."""
    dev = idx.device
    B = len(idx)
    s = sent[idx]
    dd = torch.arange(1, D + 1, device=dev).reshape(1, -1)
    J = idx.reshape(-1, 1) - dd
    inside = J >= s.reshape(-1, 1)
    Jc = J.clamp(min=0)
    zero = torch.zeros((B, 1), dtype=torch.int64, device=dev)
    xs, vs, typs, ds, isw = [zero], [torch.ones((B, 1), dtype=torch.bool, device=dev)], [0], [0], [torch.zeros(1, dtype=torch.bool)]
    xs.append(torch.zeros((B, D), dtype=torch.int64, device=dev)); vs.append(J == (s.reshape(-1, 1) - 1))
    typs += [1] * D; ds += list(range(1, D + 1)); isw.append(torch.zeros(D, dtype=torch.bool))
    if see & 1:
        xs.append(ks[Jc].long()); vs.append(inside); typs += [2] * D; ds += list(range(1, D + 1)); isw.append(torch.zeros(D, dtype=torch.bool))
    if see & 2:
        xs.append(sym[Jc].long()); vs.append(inside); typs += [3] * D; ds += list(range(1, D + 1)); isw.append(torch.ones(D, dtype=torch.bool))
    if see & 64:
        xs.append(ks[Jc[:, :1]].long() * PAIR + ks[Jc[:, 1:]].long()); vs.append(inside[:, 1:]); typs += [8] * (D - 1); ds += list(range(2, D + 1))
        isw.append(torch.zeros(D - 1, dtype=torch.bool))
    if see & 48:
        P = s.reshape(-1, 1) + torch.arange(FIRST, device=dev).reshape(1, -1)
        before = P < idx.reshape(-1, 1)
        Pc = torch.minimum(P, idx.reshape(-1, 1))
        if see & 16:
            xs.append(ks[Pc].long()); vs.append(before); typs += [6] * FIRST; ds += list(range(FIRST)); isw.append(torch.zeros(FIRST, dtype=torch.bool))
        if see & 32:
            xs.append(sym[Pc].long()); vs.append(before); typs += [7] * FIRST; ds += list(range(FIRST)); isw.append(torch.ones(FIRST, dtype=torch.bool))
    back = torch.arange(1, S.MAXH + 1, device=dev).reshape(1, -1)
    Jh = idx.reshape(-1, 1) - back
    ok = Jh >= s.reshape(-1, 1)
    Jhc = Jh.clamp(min=0)
    for bit, typ, src, word in ((4, 4, ks, False), (8, 5, sym, True)):
        if not see & bit:
            continue
        x = torch.where(ok, src[Jhc].long(), torch.full_like(Jh, -1))
        x, _ = torch.sort(x, dim=1)
        first = torch.ones_like(x, dtype=torch.bool)
        first[:, 1:] = x[:, 1:] != x[:, :-1]
        first &= x >= 0
        xs.append(x.clamp(min=0)); vs.append(first); typs += [typ] * S.MAXH; ds += [0] * S.MAXH
        isw.append(torch.full((S.MAXH,), word, dtype=torch.bool))
    X = torch.cat(xs, 1)
    V = torch.cat(vs, 1)
    isw = torch.cat(isw).to(dev).reshape(1, -1)
    h = FA.step(_col_hash(typs, ds, dev).reshape(1, -1).expand(B, -1), X)
    out = []
    for mask, maxw, k in zip(masks, maxws, kinds):
        hk = FA.step(h, torch.zeros_like(X) if k is None else k.reshape(-1, 1).expand(-1, X.shape[1])) & mask
        Vk = V & ~(isw & (X >= maxw))
        out.append((hk[Vk], Vk.sum(1)))
    return out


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


def exam_logs(sp, half, kinds_fn=None, chunk=40000, within_fn=None):
    """Word-by-word log2 guesses of every exam sentence, by the counter and with the spotter (as
    pod/spot_pod.exam_logs), the kind part worked out for many sentences at once: the sentences are
    laid end to end, each behind its own "." as when scored alone, and kinds_fn(sym, sent) is asked
    once per chunk (default: the spotter's own kind part). within_fn(sym, sent, bases), if given,
    does the same for the word part; the counter's shares it starts from are still looked up one
    sentence at a time, because the exact words before a sentence must not be the sentence before."""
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
    base, mine, wd, bases = [], [], [], []
    T = sp.top.shape[1]
    for s in ids:
        parts = np.empty((len(s) - 1, 2))
        sp.m.score_ids(s, parts)
        base.append(parts[:, 0] + parts[:, 1])
        if within_fn is not None:
            bases.append(sp.word_bases(s, 1, len(s), 1, False, threads=1))
        else:
            wd.append(sp.within(s, np.ones(len(s), dtype=np.int64)) if sp.parts & 1 else parts[:, 1].copy())
    at = 0
    while at < len(ids):
        j, n = at, 0
        while j < len(ids) and (n == 0 or n + len(ids[j]) <= chunk):
            n += len(ids[j])
            j += 1
        lens = np.array([len(x) for x in ids[at:j]])
        first = np.cumsum(lens) - lens
        sym = np.concatenate(ids[at:j])
        sent = np.repeat(first + 1, lens)
        kd = kinds_fn(sym, sent)
        if within_fn is not None:                  # shares of the whole chunk; the "." between sentences gets a dummy row
            PW = np.zeros((len(sym) - 1, T), dtype=np.float32)
            PM = np.ones(len(sym) - 1, dtype=np.float32)
            MINE = np.ones(len(sym) - 1, dtype=np.float32)
            for q in range(at, j):
                a, L = first[q - at], lens[q - at]
                PW[a:a + L - 1], PM[a:a + L - 1], MINE[a:a + L - 1] = bases[q]
            wdc = within_fn(sym, sent, (PW, PM, MINE))
        for q in range(at, j):
            a, L = first[q - at], lens[q - at]
            mine.append(kd[a:a + L - 1] + (wdc[a:a + L - 1] if within_fn is not None else wd[q]))
        at = j
    return names, sizes, base, mine


# ---------------------------------------------------------------- the word part on the device

class WordHead:
    """The spotter's word part on the device: the rows' weights (W, the table of spot.Spotter.W: one
    weight per row and top word of the kind) and, when the kind part has a hidden layer, a table U
    that turns the same hidden numbers into a push on each top word of the kind.
    The counter's shares it starts from come from the host (spot.Spotter.word_bases)."""

    def __init__(self, C, T, dev, bits=22, a0=1.0, hidden=0, lr2=0.002, real=torch.float32):
        self.T, self.dev, self.real, self.mask = T, dev, real, (1 << bits) - 1
        self.W = torch.zeros((1 << bits, T), dtype=real, device=dev)
        self.A = torch.full((1 << bits, T), a0, dtype=real, device=dev)
        self.U = self.opt = None
        if hidden:
            self.U = torch.zeros((C, T, hidden), dtype=real, device=dev, requires_grad=True)
            self.opt = torch.optim.Adam([self.U], lr=lr2)

    def pushes(self, flat, per, k, h):
        f = TF.embedding_bag(flat, self.W, torch.cumsum(per, 0) - per, mode="sum")
        if self.U is not None and h is not None:
            f = f + torch.bmm(self.U[k], h.unsqueeze(2)).squeeze(2)
        return f.clamp(-30.0, 30.0)

    def to_host(self):
        wh = object.__new__(WordHead)
        wh.__dict__.update(self.__dict__)
        wh.dev = torch.device("cpu")
        wh.W, wh.A, wh.opt = self.W.cpu(), None, None
        wh.U = self.U.detach().cpu() if self.U is not None else None
        return wh


def word_guess(pw, pm, mine, y, f):
    """The word part's guess from the counter's shares and the pushes f: (share of the word that is
    there after the pushes, the sum everything is rescaled by, the top words' new shares)."""
    e = pw * torch.exp(f)
    z = pm + (e - pw).sum(1)
    ar = torch.arange(len(y), device=y.device)
    new = torch.where(y >= 0, e[ar, y.clamp(min=0)], mine)
    return new, z, e


def step_rows(W, A, flat, per, g, lr, real):
    """One batch's step of the rows' weights: each weight gets the sum of its words' pushes g, its
    step history the sum of their squares (as in learn)."""
    B = len(per)
    ar = torch.arange(B, device=g.device)
    uniq, inv = torch.unique(flat, return_inverse=True)
    M = torch.sparse_coo_tensor(torch.stack([inv, torch.repeat_interleave(ar, per)]), torch.ones(len(flat), dtype=real, device=g.device),
                                (len(uniq), B)).coalesce()
    a = A[uniq] + torch.sparse.mm(M, g * g)
    A[uniq] = a
    W[uniq] -= lr * torch.sparse.mm(M, g) / torch.sqrt(a + 1e-12)


def learn_both(lay, sym, sent, places, bases, slot, net=None, wh=None, hidden=0, T=64, lr=0.05, lr2=0.002, a0=1.0, batch=2048,
               D=8, see=15, maxw=30000, kind_part=True, linear=True, word_hidden=True, warm=256, lr_w=None, loo=True):
    """One pass of the kind part and the word part together over the words at `places`.
    bases = (PW, PM, MINE) from spot.Spotter.word_bases for the same places (numpy, on the host);
    slot: for every word its place among its kind's top words, or -1 (spot.Spotter.slot, on the device).
    With hidden > 0 both parts share one hidden layer (see Net); the rows' weights are stepped as in learn.
    With fresh weights the first batches are small (warm, doubling), as in learn: a weight that a whole
    large batch pushes the same way would otherwise take one far too long step."""
    dev, real, C = lay.dev, lay.real, lay.C
    size = min(warm, batch) if wh is None else batch
    if net is None and (hidden or kind_part):
        net = Net(C, max(hidden, 1), dev, a0=a0, lr2=lr2, linear=linear, real=real)
    if wh is None:
        wh = WordHead(C, T, dev, a0=a0, hidden=hidden if word_hidden else 0, lr2=lr2, real=real)
    PW, PM, MINE = bases                             # sym, lay.ks may be 32-bit and sent a Starts: nothing as long as the text is copied here
    st = torch.zeros(5, dtype=torch.float64, device=dev)
    nxt = 0
    while nxt < len(places):
        at = nxt
        idx = places[at:at + size]
        nxt = at + size
        size = min(batch, size * 2)
        B = len(idx)
        ar = torch.arange(B, device=dev)
        k = lay.ks[idx].long()
        wi = sym[idx].long()
        y = torch.where(wi < len(slot), slot[wi.clamp(max=len(slot) - 1)].long(), torch.full_like(wi, -1))
        pw = torch.from_numpy(PW[at:at + B]).to(dev)
        pm = torch.from_numpy(PM[at:at + B]).to(dev)
        mine = torch.from_numpy(MINE[at:at + B]).to(dev)
        (flat, per), (flat_w, per_w) = rows2(sym, lay.ks, sent, idx, (net.mask if net is not None else (1 << 20) - 1, wh.mask), D, see,
                                             (maxw, 1 << 30), (None, k))
        offs = torch.cumsum(per, 0) - per
        h = None
        loss = 0.0
        if hidden:
            h = TF.relu(net.E(flat & net.emask, offs) + net.b1)
        if kind_part:
            p = lay.base(idx, loo)                  # loo=False: these words were not counted (bases must be made the same way)
            f = TF.embedding_bag(flat, net.W, offs, mode="sum") if net.linear else 0.0
            if hidden:
                f = f + h @ net.U.T
            lq = torch.log_softmax(torch.log(p.clamp(min=1e-30)) + f.clamp(-30.0, 30.0), 1)
            loss = loss - lq[ar, k].sum()
        fw = wh.pushes(flat_w, per_w, k, h)
        new, z, e = word_guess(pw, pm, mine, y, fw)
        loss = loss - torch.log((new / z).clamp(min=1e-30)).sum()
        if hidden:
            net.opt_e.zero_grad()
            net.opt_u.zero_grad()
            if wh.opt is not None:
                wh.opt.zero_grad()
            (loss / B).backward()
            net.opt_e.step()
            net.opt_u.step()
            if wh.opt is not None:
                wh.opt.step()
        with torch.no_grad():
            st[0] += B
            if kind_part:
                st[1] -= torch.log2(p[ar, k].clamp(min=1e-30)).sum()
                st[2] -= lq[ar, k].sum() / math.log(2)
                if net.linear:
                    q = torch.exp(lq.detach())
                    q[ar, k] -= 1.0
                    step_rows(net.W, net.A, flat, per, q, lr, real)
            st[3] -= torch.log2((mine / pm).clamp(min=1e-30, max=1.0)).sum()
            st[4] -= torch.log2((new / z).clamp(min=1e-30, max=1.0)).sum()
            g = (e / z.reshape(-1, 1)).detach()
            g[ar[y >= 0], y[y >= 0]] -= 1.0
            step_rows(wh.W, wh.A, flat_w, per_w, g, lr if lr_w is None else lr_w, real)      # lr_w: a step of its own for the word part
    n = float(st[0])
    return net, wh, (int(n), float(st[1]) / n, float(st[2]) / n, float(st[3]) / n, float(st[4]) / n)


def within_deep(net, wh, sp, sym, sent, bases=None):
    """log2 P(word | kind, sentence so far) for sym[1:] by a WordHead on the processor (what
    spot.Spotter.within gives for the rows alone). bases: the counter's shares if already worked out."""
    sym = np.asarray(sym, dtype=np.int32)
    if bases is None:
        bases = sp.word_bases(sym, 1, len(sym), 1, False, threads=1)
    PW, PM, MINE = (torch.from_numpy(x) for x in bases)
    kt = torch.from_numpy(sp.m.kind[sym].astype(np.int64))
    st = torch.from_numpy(sym).long()
    sent = torch.from_numpy(np.asarray(sent, dtype=np.int64))
    idx = torch.arange(1, len(sym))
    with torch.no_grad():
        h = None
        if wh.U is not None:
            flat, per = rows(st, kt, sent, idx, net.mask, sp.D, sp.ksee, sp.maxw)
            h = TF.relu(net.E(flat & net.emask, torch.cumsum(per, 0) - per) + net.b1)
        flat_w, per_w = rows(st, kt, sent, idx, wh.mask, sp.D, sp.see, 1 << 30, kt[1:])
        slot = torch.from_numpy(sp.slot.astype(np.int64))
        y = torch.where(st[1:] < len(slot), slot[st[1:].clamp(max=len(slot) - 1)], torch.full_like(st[1:], -1))   # a word the counter never saw has no place
        new, z, _ = word_guess(PW, PM, MINE, y, wh.pushes(flat_w, per_w, kt[1:], h))
        return torch.log2((new / z).clamp(min=1e-30, max=1.0)).double().numpy()


# ---------------------------------------------------------------- a recurrent hidden layer in place of the bag

class SeqNet:
    """The rows' weights (W, as in Net) and, in place of the bag of row vectors, a recurrent hidden
    layer: a GRU reads the sentence so far one word at a time, each word as the vector of its kind
    plus, for the most frequent words, a vector of its own. U turns its state into a push on every
    kind; P narrows the state for the word part (WordHead.U then turns that into a push on each top
    word of the kind). P(kind) = chain's guess x exp(rows' weights + U state), rescaled.
    No attention anywhere. A recurrent net on top of a counter with kinds is a known kind of model
    (class-based recurrent language models of about 2011); here the counter is the starting guess."""

    def __init__(self, C, hidden, dev, kbits=20, a0=1.0, lr2=0.002, real=torch.float32, seed=0, emb=128, maxw=30000, layers=1, wproj=64, lmax=64):
        torch.manual_seed(seed)
        self.C, self.hidden, self.dev, self.real, self.linear = C, hidden, dev, real, True
        self.maxw, self.wproj, self.lmax = maxw, wproj, lmax
        self.mask = (1 << kbits) - 1
        self.W = torch.zeros((1 << kbits, C), dtype=real, device=dev)
        self.A = torch.full((1 << kbits, C), a0, dtype=real, device=dev)
        self.ek = torch.nn.Embedding(C + 1, emb).to(dev)
        self.ew = torch.nn.Embedding(maxw + 1, emb).to(dev)        # the last one: any rarer word
        torch.nn.init.normal_(self.ek.weight, std=0.5)
        torch.nn.init.normal_(self.ew.weight, std=0.5)
        self.gru = torch.nn.GRU(emb, hidden, num_layers=layers, batch_first=True).to(dev)
        self.U = torch.zeros((C, hidden), dtype=real, device=dev, requires_grad=True)
        self.P = torch.nn.Linear(hidden, wproj, bias=False).to(dev) if wproj else None
        self.pars = list(self.ek.parameters()) + list(self.ew.parameters()) + list(self.gru.parameters()) + [self.U] + (list(self.P.parameters()) if wproj else [])
        self.opt = torch.optim.Adam(self.pars, lr=lr2)
        self.rng = np.random.RandomState(seed)
        self.seen = None

    def weights(self):
        return int(sum(p.numel() for p in self.pars))

    def to_host(self):
        import copy
        net = object.__new__(SeqNet)
        net.__dict__.update(self.__dict__)
        net.dev = torch.device("cpu")
        net.W, net.A = self.W.cpu(), None
        net.ek, net.ew, net.gru = (copy.deepcopy(x).cpu() for x in (self.ek, self.ew, self.gru))
        net.P = copy.deepcopy(self.P).cpu() if self.P is not None else None
        net.U = self.U.detach().cpu()
        net.pars = net.opt = None
        return net


def pieces(sent, idx, lmax, floor):
    """The words idx (one after another in the text) cut into the pieces the recurrent layer reads from
    an empty state: a piece begins where a sentence begins, at `floor`, and every lmax words after.
    Returns the pieces' first words and their lengths."""
    s = torch.minimum(sent[idx].clamp(min=floor), idx)
    new = ((idx - s) % lmax) == 0
    new[0] = True
    return idx[new], torch.bincount(torch.cumsum(new, 0) - 1, minlength=int(new.sum()))


def seq_hidden(net, sym, ks, st, ln):
    """The recurrent layer's state before each word of the pieces (first words st, lengths ln), having
    read the words of the piece before it and, first of all, the word just before the piece (a
    sentence's end mark when the piece is a sentence). Returns [words, hidden] and the words' places."""
    L = int(ln.max())
    ar = torch.arange(L, device=st.device).reshape(1, -1)
    P = st.reshape(-1, 1) + ar
    M = ar < ln.reshape(-1, 1)
    prev = (P - 1).clamp(min=0, max=len(ks) - 1)
    x = net.ek(ks[prev].long()) + net.ew(sym[prev].long().clamp(max=net.maxw))
    out, _ = net.gru(x)
    return out[M], P[M]


def learn_seq(lay, sym, sent, a, b, bases, slot, net=None, wh=None, hidden=256, T=64, lr=0.05, lr2=0.002, a0=1.0, batch=16384,
              D=8, see=15, maxw=30000, warm=256, lr_w=None, loo=True, emb=128, layers=1, wproj=64, lmax=64, clip=1.0):
    """One pass of both parts over the words a..b-1 of the text, with a recurrent hidden layer (SeqNet)
    in place of learn_both's bag. bases = (PW, PM, MINE) for those words in order. The words are taken
    a sentence at a time (pieces), sentences of like length together, about `batch` words per step, the
    steps in a shuffled order; the rows' weights are stepped as in learn, everything else by Adam."""
    dev, real, C = lay.dev, lay.real, lay.C
    fresh = net is None
    if net is None:
        net = SeqNet(C, hidden, dev, a0=a0, lr2=lr2, real=real, emb=emb, maxw=maxw, layers=layers, wproj=wproj, lmax=lmax)
    if wh is None:
        wh = WordHead(C, T, dev, a0=a0, hidden=wproj, lr2=lr2, real=real)
    PW, PM, MINE = (torch.from_numpy(x).to(dev) for x in bases)
    st, ln = pieces(sent, torch.arange(a, b, device=dev), net.lmax, a)
    lens = ln.cpu().numpy()
    groups, p = [], 0
    if fresh:                                       # fresh weights: the first steps are small (as in learn)
        size = min(warm, batch)
        while size < batch and p < len(lens):
            q = min(len(lens), p + 1 + int(np.searchsorted(np.cumsum(lens[p:]), size)))
            groups.append(np.arange(p, q))
            p, size = q, size * 2
    rest = np.arange(p, len(lens))
    rest = rest[np.argsort(lens[rest], kind="stable")]
    if len(rest):
        cuts = np.flatnonzero(np.diff((np.cumsum(lens[rest]) - 1) // batch)) + 1
        gs = np.split(rest, cuts)
        net.rng.shuffle(gs)
        groups += gs
    stt = torch.zeros(5, dtype=torch.float64, device=dev)
    for g in groups:
        gi = torch.from_numpy(g).to(dev)
        h, idx = seq_hidden(net, sym, lay.ks, st[gi], ln[gi])
        B = len(idx)
        ar = torch.arange(B, device=dev)
        k = lay.ks[idx].long()
        wi = sym[idx].long()
        y = torch.where(wi < len(slot), slot[wi.clamp(max=len(slot) - 1)].long(), torch.full_like(wi, -1))
        pw, pm, mine = PW[idx - a], PM[idx - a], MINE[idx - a]
        (flat, per), (flat_w, per_w) = rows2(sym, lay.ks, sent, idx, (net.mask, wh.mask), D, see, (maxw, 1 << 30), (None, k))
        offs = torch.cumsum(per, 0) - per
        p0 = lay.base(idx, loo)
        f = TF.embedding_bag(flat, net.W, offs, mode="sum") + h @ net.U.T
        lq = torch.log_softmax(torch.log(p0.clamp(min=1e-30)) + f.clamp(-30.0, 30.0), 1)
        loss = -lq[ar, k].sum()
        fw = wh.pushes(flat_w, per_w, k, net.P(h) if net.P is not None else None)
        new, z, e = word_guess(pw, pm, mine, y, fw)
        loss = loss - torch.log((new / z).clamp(min=1e-30)).sum()
        net.opt.zero_grad()
        if wh.opt is not None:
            wh.opt.zero_grad()
        (loss / B).backward()
        torch.nn.utils.clip_grad_norm_(net.pars, clip)
        net.opt.step()
        if wh.opt is not None:
            wh.opt.step()
        with torch.no_grad():
            stt[0] += B
            stt[1] -= torch.log2(p0[ar, k].clamp(min=1e-30)).sum()
            stt[2] -= lq[ar, k].sum() / math.log(2)
            q = torch.exp(lq.detach())
            q[ar, k] -= 1.0
            step_rows(net.W, net.A, flat, per, q, lr, real)
            stt[3] -= torch.log2((mine / pm).clamp(min=1e-30, max=1.0)).sum()
            stt[4] -= torch.log2((new / z).clamp(min=1e-30, max=1.0)).sum()
            gw = (e / z.reshape(-1, 1)).detach()
            gw[ar[y >= 0], y[y >= 0]] -= 1.0
            step_rows(wh.W, wh.A, flat_w, per_w, gw, lr if lr_w is None else lr_w, real)
    n = float(stt[0])
    return net, wh, (int(n), float(stt[1]) / n, float(stt[2]) / n, float(stt[3]) / n, float(stt[4]) / n)


def seq_states(net, st, kt, sent, idx, many=2048):
    """The recurrent layer's state before each of the words idx (one after another) on the processor,
    [len(idx), hidden]. Kept for the next call on the same text (the kind part and the word part ask in turn)."""
    key = (len(st), hash(st.numpy().tobytes()), hash(sent.numpy().tobytes()))
    if net.seen is not None and net.seen[0] == key:
        return net.seen[1]
    s0, ln = pieces(sent, idx, net.lmax, int(idx[0]))
    order = torch.argsort(ln, stable=True)
    H = torch.zeros((len(idx), net.hidden), dtype=net.real)
    for q in range(0, len(order), many):
        g = order[q:q + many]
        h, where = seq_hidden(net, st, kt, s0[g], ln[g])
        H[where - int(idx[0])] = h
    net.seen = (key, H)
    return H


def kinds_seq(net, sp, sym, sent):
    """log2 P(kind | sentence so far) for sym[1:] by a SeqNet on the processor (as kinds_deep for a Net)."""
    m = sp.m
    sym = np.asarray(sym, dtype=np.int32)
    k = m.kind[sym].astype(np.int32)
    pk = np.zeros((len(sym) - 1, m.C))
    chain_all(m.K.keys, m.K.cnt, m.K.tot, m.K.n1, m.K.n2, m.K.n3, m.knk[0], m.stack(k), m.off[0], m.gran[0], m.gmap, m.lens[0, :m.nlev[0]], m.C, pk)
    idx = torch.arange(1, len(sym))
    kt = torch.from_numpy(k).long()
    st = torch.from_numpy(sym).long()
    sent = torch.from_numpy(np.asarray(sent, dtype=np.int64))
    with torch.no_grad():
        flat, per = rows(st, kt, sent, idx, net.mask, sp.D, sp.ksee, sp.maxw)
        h = seq_states(net, st, kt, sent, idx)
        f = TF.embedding_bag(flat, net.W, torch.cumsum(per, 0) - per, mode="sum") + h @ net.U.T
        lq = torch.log_softmax(torch.log(torch.from_numpy(pk).to(net.real).clamp(min=1e-30)) + f.clamp(-30.0, 30.0), 1)
        return (lq[torch.arange(len(idx)), kt[1:]] / math.log(2)).double().numpy()


def within_seq(net, wh, sp, sym, sent, bases=None):
    """log2 P(word | kind, sentence so far) for sym[1:] by a WordHead fed by a SeqNet (as within_deep)."""
    sym = np.asarray(sym, dtype=np.int32)
    if bases is None:
        bases = sp.word_bases(sym, 1, len(sym), 1, False, threads=1)
    PW, PM, MINE = (torch.from_numpy(x) for x in bases)
    kt = torch.from_numpy(sp.m.kind[sym].astype(np.int64))
    st = torch.from_numpy(sym).long()
    sent = torch.from_numpy(np.asarray(sent, dtype=np.int64))
    idx = torch.arange(1, len(sym))
    with torch.no_grad():
        h = net.P(seq_states(net, st, kt, sent, idx)) if (wh.U is not None and net.P is not None) else None
        flat_w, per_w = rows(st, kt, sent, idx, wh.mask, sp.D, sp.see, 1 << 30, kt[1:])
        slot = torch.from_numpy(sp.slot.astype(np.int64))
        y = torch.where(st[1:] < len(slot), slot[st[1:].clamp(max=len(slot) - 1)], torch.full_like(st[1:], -1))
        new, z, _ = word_guess(PW, PM, MINE, y, wh.pushes(flat_w, per_w, kt[1:], h))
        return torch.log2((new / z).clamp(min=1e-30, max=1.0)).double().numpy()
