"""One architecture for both racers.

A small causal transformer over bytes. Ordinary layers see only the current
window. A few "memory" layers also look things up in everything read so far.

The memory is the text itself. Every position of it gets a key, made by a
small network from the few symbols just before that position, and its value is
the symbol found there. A memory layer asks a question built from the deep
state ("a context like mine"), finds the best-matching positions in the whole
past by exact top-k search, and gets back a weighted picture of which symbols
came next there.

Because keys are made from the raw symbols, they are rebuilt whenever the
weights or the symbol assignment change. So nothing in memory is ever stale,
and the Newborn's symbols can be shuffled anew at every training step: its
weights can never learn a particular life, only how to learn.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Cfg:
    vocab: int = 256
    d: int = 448
    n_layer: int = 8
    n_head: int = 8
    mem_at: tuple = (2, 5)      # blocks that carry a memory layer
    mem_heads: int = 4
    mem_dk: int = 32            # key size per head
    mem_dv: int = 32            # value size per head
    mem_n: int = 16             # symbols of context a key is made from
    mem_de: int = 32            # symbol embedding inside the key network
    mem_hk: int = 128           # hidden width of the key network
    seg: int = 1024             # window length
    topk: int = 64              # memory positions retrieved per query
    blk: int = 32               # block size of the two-level exact search
    drop: float = 0.0


def rope_cache(T, dim, device):
    inv = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device).float() / dim))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    return f.cos()[None, None], f.sin()[None, None]


def rope(x, cos, sin):
    T = x.shape[-2]
    c, s = cos[:, :, :T].to(x.dtype), sin[:, :, :T].to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)


@torch.no_grad()
def search(q, K, m, topk, blk, budget=3 << 30):
    """Exact top-k inner-product search of each query against its own memory.

    q [B,T,D]; K [Bb,M,D] with Bb == B (one memory per row) or Bb == 1 (one
    memory shared by all rows); m [B] number of valid entries per row.
    Returns idx [B,T,topk] and valid [B,T,topk].
    Two levels: the best score of every block of `blk` neighbours, the best
    `topk` blocks, then the best `topk` entries inside them. Every true top-k
    entry lies in one of the top-k blocks, so the result is exact.
    """
    B, T, D = q.shape
    dev = q.device
    idx = torch.zeros(B, T, topk, dtype=torch.long, device=dev)
    val = torch.full((B, T, topk), float("-inf"), device=dev, dtype=torch.float32)
    q = q.to(K.dtype)
    order = torch.argsort(m).tolist()
    mm = m.tolist()
    bytes_per = 2 if K.dtype == torch.float16 else 4
    i = 0
    while i < B:
        if mm[order[i]] == 0:
            i += 1
            continue
        j = i + 1
        while j < B and (j - i + 1) * T * (mm[order[j]] + blk) * bytes_per <= budget:
            j += 1
        rows = torch.tensor(order[i:j], device=dev)
        g = j - i
        mr = m[rows]
        Mc = min(-(-int(mr.max()) // blk) * blk, K.shape[1])
        Kg = K[:, :Mc] if K.shape[0] == 1 else K[rows, :Mc]
        s = torch.matmul(q[rows], Kg.transpose(1, 2))           # [g,T,Mc]
        if Mc <= topk * blk or Mc % blk != 0:
            pos = torch.arange(Mc, device=dev)
            s.masked_fill_((pos[None, :] >= mr[:, None])[:, None, :], float("-inf"))
            kk = min(topk, Mc)
            v, ix = s.topk(kk, dim=-1)
        else:
            nb = Mc // blk
            sb = s.view(g, T, nb, blk)
            bm = sb.amax(-1)
            bstart = torch.arange(nb, device=dev) * blk
            bm.masked_fill_((bstart[None, :] >= mr[:, None])[:, None, :], float("-inf"))
            _, bi = bm.topk(topk, dim=-1)                        # [g,T,topk]
            cand = torch.gather(sb, 2, bi[..., None].expand(g, T, topk, blk))
            cpos = bi[..., None] * blk + torch.arange(blk, device=dev)
            cand = cand.masked_fill(cpos >= mr[:, None, None, None], float("-inf"))
            v, ci = cand.view(g, T, topk * blk).topk(topk, dim=-1)
            ix = cpos.view(g, T, topk * blk).gather(2, ci)
            kk = topk
        idx[rows, :, :kk] = ix
        val[rows, :, :kk] = v.float()
        del s
        i = j
    return idx, val > float("-inf")


class Memory:
    """The text read so far, in the model's current symbols, with its keys."""

    def __init__(self, tok, K, m):
        self.tok, self.K, self.m = tok, K, m


class LocalAttn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h = c.n_head
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.o = nn.Linear(c.d, c.d, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class MemAttn(nn.Module):
    """One softmax over (a) the positions of the current window, causally, and
    (b) the top-k positions retrieved from the memory. What comes back is a
    soft count of the symbols found at those positions."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        H = c.mem_heads
        self.q = nn.Linear(c.d, H * c.mem_dk, bias=False)
        self.v = nn.Linear(c.d, H * c.mem_dv, bias=False)
        self.o = nn.Linear(H * c.mem_dv, c.d, bias=False)
        self.log_tau = nn.Parameter(torch.full((H,), math.log(10.0)))
        self.gain = nn.Parameter(torch.ones(()))
        self.f = nn.Linear(4 * H, c.d, bias=False)      # match-quality features

    def forward(self, x, ctx):
        tok, kwin, knext, mem, m, topk, emb_w, ptr = ctx
        c = self.c
        B, T, _ = x.shape
        H = c.mem_heads
        qx = self.q(x)
        with torch.autocast(x.device.type, enabled=False):
            tau = self.log_tau.clamp(max=math.log(50.0)).exp()
            # The question starts out as "the key the next position will get",
            # i.e. find places that follow a context like mine; the deep state
            # then learns to bend it.
            q = knext.float().view(B, T, H, c.mem_dk) + qx.float().view(B, T, H, c.mem_dk)
            q = F.normalize(q, dim=-1) * tau[None, None, :, None]
            s = torch.einsum("bthd,bshd->bhts", q, kwin.float().view(B, T, H, c.mem_dk))
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            s = s.masked_fill(~causal, float("-inf"))
            tr = None
            if mem is not None and int(m.max()) > 0:
                idx, valid = search(q.reshape(B, T, H * c.mem_dk).detach(), mem.K, m, topk or c.topk, c.blk)
                if mem.K.shape[0] == 1:
                    kr, tr = mem.K[0][idx], mem.tok[0][idx]
                else:
                    r = torch.arange(B, device=x.device)[:, None, None]
                    kr, tr = mem.K[r, idx], mem.tok[r, idx]
                kk = idx.shape[-1]
                s_mem = torch.einsum("bthd,btkhd->bhtk", q, kr.float().view(B, T, kk, H, c.mem_dk))
                s = torch.cat([s, s_mem.masked_fill(~valid[:, None], float("-inf"))], -1)
            a = s.softmax(-1)
            hist = torch.zeros(B, H, T, c.vocab, device=x.device, dtype=a.dtype)
            hist.scatter_add_(-1, tok[:, None, None, :].expand(B, H, T, T), a[..., :T])
            if tr is not None:
                hist.scatter_add_(-1, tr[:, None].expand(B, H, T, kk), a[..., T:])
            # how many matches (a soft count), how good the best one is, how
            # peaked the answer is, and how much of it came from the far past
            t = tau[None, :, None]
            feats = torch.stack([torch.logsumexp(s, -1) - t, s.amax(-1) / t, hist.amax(-1),
                                 a[..., T:].sum(-1)], -1)
            feats = feats.permute(0, 2, 1, 3).reshape(B, T, 4 * H)
        ptr.append(hist)
        vt = self.v(emb_w).view(c.vocab, H, c.mem_dv)
        out = torch.einsum("bhtv,vhd->bthd", hist.to(vt.dtype), vt)
        # plus a direct path: the average embedding of the symbols that were found
        direct = torch.matmul(hist.mean(1).to(emb_w.dtype), emb_w)
        return self.o(out.reshape(B, T, H * c.mem_dv)) + self.gain * direct + self.f(feats.to(direct.dtype))


class Block(nn.Module):
    def __init__(self, c, has_mem):
        super().__init__()
        self.c = c
        self.n1 = nn.LayerNorm(c.d)
        self.attn = LocalAttn(c)
        self.mem = MemAttn(c) if has_mem else None
        self.nm = nn.LayerNorm(c.d) if has_mem else None
        self.n2 = nn.LayerNorm(c.d)
        self.mlp = nn.Sequential(nn.Linear(c.d, 4 * c.d), nn.GELU(), nn.Linear(4 * c.d, c.d))

    def forward(self, x, cos, sin, ctx):
        p, tr = self.c.drop, self.training
        x = x + F.dropout(self.attn(self.n1(x), cos, sin), p, tr)
        if self.mem is not None:
            x = x + F.dropout(self.mem(self.nm(x), ctx), p, tr)
        return x + F.dropout(self.mlp(self.n2(x)), p, tr)


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        self.emb = nn.Embedding(c.vocab, c.d)
        # key network: symbols before a position -> the key of that position
        # Each head has its own slice of it. At the start, each head listens
        # mostly to the nearest symbols, one head to very few and the last to
        # many, so the heads begin as matchers of short to long contexts.
        self.kemb = nn.Embedding(c.vocab, c.mem_de)
        hh = c.mem_hk // c.mem_heads
        self.kc = nn.Conv1d(c.mem_de, c.mem_heads * hh, c.mem_n)
        self.kl = nn.Conv1d(c.mem_heads * hh, c.mem_heads * c.mem_dk, 1, groups=c.mem_heads)
        self.blocks = nn.ModuleList([Block(c, i in c.mem_at) for i in range(c.n_layer)])
        self.nf = nn.LayerNorm(c.d)
        self.mix = nn.Linear(c.d, 1 + len(c.mem_at) * c.mem_heads)
        self.apply(self._init)
        nn.init.normal_(self.kemb.weight, std=1.0)
        nn.init.normal_(self.kc.weight, std=1.0 / math.sqrt(c.mem_de))
        nn.init.zeros_(self.kc.bias)
        nn.init.normal_(self.kl.weight, std=1.0 / math.sqrt(hh))
        nn.init.zeros_(self.kl.bias)
        with torch.no_grad():
            H, n = c.mem_heads, c.mem_n
            dist = torch.arange(n - 1, -1, -1).float()              # 0 for the nearest symbol
            for h in range(H):
                lam = 0.35 + 0.55 * (h / (H - 1) if H > 1 else 1.0)
                self.kc.weight[h * hh:(h + 1) * hh] *= (lam ** dist)[None, None, :]
        for n, p in self.named_parameters():
            if n.endswith("o.weight") or n.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.n_layer))
            if n.endswith("mem.q.weight"):
                nn.init.zeros_(p)
        self._rope = None

    @staticmethod
    def _init(mod):
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            nn.init.normal_(mod.weight, std=0.02)
            if getattr(mod, "bias", None) is not None:
                nn.init.zeros_(mod.bias)

    def keys(self, e):
        """e [B,L,de] symbol embeddings -> [B,L,H*dk]; the key of position j is
        made from positions j-n .. j-1 only, and is unit length per head."""
        c = self.cfg
        x = F.pad(e.transpose(1, 2), (c.mem_n, 0))[:, :, :-1]
        k = self.kl(torch.tanh(self.kc(x))).transpose(1, 2)
        B, L, _ = k.shape
        return F.normalize(k.float().view(B, L, c.mem_heads, c.mem_dk), dim=-1).view(B, L, -1)

    @torch.no_grad()
    def index(self, tok, m=None, budget=1 << 30):
        """Build the memory for text tok [B,M] (already in model symbols)."""
        c = self.cfg
        B, M = tok.shape
        dev = tok.device
        dt = torch.float16 if dev.type == "cuda" else torch.float32
        K = torch.zeros(B, M, c.mem_heads * c.mem_dk, device=dev, dtype=dt)
        step = max(c.seg, budget // (c.mem_hk * 8))
        n = c.mem_n
        for b in range(B):
            Mb = M if m is None else int(m[b])
            for p in range(0, Mb, step):
                lo = max(0, p - n)
                e = self.kemb(tok[b:b + 1, lo:min(p + step, Mb)])
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    k = self.keys(e)
                K[b, p:min(p + step, Mb)] = k[0, p - lo:].to(dt)
        if m is None:
            m = torch.full((B,), M, dtype=torch.long, device=dev)
        return Memory(tok, K, m)

    def forward(self, tok, mem=None, m=None, tail=False, topk=None):
        """tok [B,T] -> hidden [B,T,d]. With a memory, row b also sees its
        first m[b] positions (default: all). tail=True means the window
        continues the memory's text right after position m, so the first keys
        of the window are made from the last symbols of the memory."""
        c = self.cfg
        B, T = tok.shape
        if self._rope is None or self._rope[0].device != tok.device or self._rope[0].shape[2] < T:
            self._rope = rope_cache(max(c.seg, T), c.d // c.n_head, tok.device)
        cos, sin = self._rope
        if mem is not None and m is None:
            m = mem.m
        n = c.mem_n
        ek = self.kemb(tok)
        if mem is not None and tail:
            pos = m[:, None] - n + torch.arange(n, device=tok.device)
            r = torch.arange(B, device=tok.device)[:, None] if mem.tok.shape[0] > 1 else torch.zeros_like(pos)
            et = self.kemb(mem.tok[r, pos.clamp(min=0)]) * (pos >= 0)[..., None]
        else:
            et = torch.zeros(B, n, c.mem_de, device=tok.device, dtype=ek.dtype)
        ks = self.keys(torch.cat([et, ek, torch.zeros_like(ek[:, :1])], 1))
        kwin, knext = ks[:, n:n + T], ks[:, n + 1:n + T + 1]
        ptr = []
        ctx = (tok, kwin, knext, mem, m, topk, self.emb.weight, ptr)
        x = self.emb(tok)
        for b in self.blocks:
            x = b(x, cos, sin, ctx)
        return self.nf(x), ptr

    def nll(self, out, target, allowed=None):
        """Cost in nats of each target symbol. The prediction is a learned
        mixture, in probability space, of the network's own guess and of what
        each memory head found (the symbols that followed similar contexts).
        target holds positions in `allowed` when that is given, else symbols."""
        h, ptr = out
        w = self.emb.weight if allowed is None else self.emb.weight[allowed]
        own = F.log_softmax(F.linear(h, w).float(), -1).gather(-1, target[..., None])[..., 0]    # [B,T]
        tid = target if allowed is None else allowed[target]
        hist = torch.cat(ptr, 1)                                                                # [B,C,T,V]
        B, C, T, _ = hist.shape
        found = hist.gather(-1, tid[:, None, :, None].expand(B, C, T, 1))[..., 0]               # [B,C,T]
        comp = torch.cat([own[:, None], torch.log(found.clamp_min(1e-12))], 1)                  # [B,1+C,T]
        gate = F.log_softmax(self.mix(h).float(), -1).permute(0, 2, 1)
        return -torch.logsumexp(comp + gate, 1)
