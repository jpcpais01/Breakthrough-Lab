"""A plain encoder-decoder transformer over the formal language, with beam search."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .lang import VOCAB, PAD, BOS, EOS

MAX_SRC_LEN, MAX_TGT_LEN = 256, 64


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, mem, mask=None, causal=False):
        B, L, d = x.shape
        S = mem.size(1)
        q = self.q(x).view(B, L, self.h, -1).transpose(1, 2)
        k = self.k(mem).view(B, S, self.h, -1).transpose(1, 2)
        v = self.v(mem).view(B, S, self.h, -1).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.o(y.transpose(1, 2).reshape(B, L, d))


class Block(nn.Module):
    def __init__(self, d, heads, cross):
        super().__init__()
        self.n1, self.att = nn.LayerNorm(d), Attention(d, heads)
        self.cross = cross
        if cross:
            self.n2, self.xatt = nn.LayerNorm(d), Attention(d, heads)
        self.n3 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, self_mask=None, mem=None, mem_mask=None):
        h = self.n1(x)
        x = x + self.att(h, h, self_mask, causal=self.cross)
        if self.cross:
            x = x + self.xatt(self.n2(x), mem, mem_mask)
        return x + self.ff(self.n3(x))


class Seq2Seq(nn.Module):
    def __init__(self, width=512, layers=6, heads=8):
        super().__init__()
        self.cfg = dict(width=width, layers=layers, heads=heads)
        self.tok = nn.Embedding(len(VOCAB), width, padding_idx=PAD)
        self.pos_src = nn.Embedding(MAX_SRC_LEN, width)
        self.pos_tgt = nn.Embedding(MAX_TGT_LEN, width)
        self.enc = nn.ModuleList(Block(width, heads, False) for _ in range(layers))
        self.dec = nn.ModuleList(Block(width, heads, True) for _ in range(layers))
        self.n_enc, self.n_dec = nn.LayerNorm(width), nn.LayerNorm(width)
        self.scale = math.sqrt(width)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def encode(self, src):
        keep = (src != PAD)[:, None, None, :]                  # (B, 1, 1, S)
        x = self.tok(src) * self.scale + self.pos_src(torch.arange(src.size(1), device=src.device))
        for blk in self.enc:
            x = blk(x, keep)
        return self.n_enc(x), keep

    def decode(self, tgt_in, mem, keep):
        x = self.tok(tgt_in) * self.scale + self.pos_tgt(torch.arange(tgt_in.size(1), device=tgt_in.device))
        for blk in self.dec:
            x = blk(x, None, mem, keep)
        return self.n_dec(x) @ self.tok.weight.t()             # tied output weights

    def forward(self, src, tgt):
        """Mean cross-entropy of tgt (BOS ... EOS, padded) given src."""
        mem, keep = self.encode(src)
        logits = self.decode(tgt[:, :-1], mem, keep)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                               tgt[:, 1:].reshape(-1), ignore_index=PAD)

    @torch.no_grad()
    def beam(self, src, k=10, max_len=MAX_TGT_LEN - 2):
        """The k most probable answers per source, best first: (B, k, T) token ids."""
        B, V, dev = src.size(0), len(VOCAB), src.device
        mem, keep = self.encode(src)
        mem, keep = mem.repeat_interleave(k, 0), keep.repeat_interleave(k, 0)
        seqs = torch.full((B * k, 1), BOS, dtype=torch.long, device=dev)
        scores = torch.full((B, k), -1e9, device=dev)
        scores[:, 0] = 0
        done = torch.zeros(B * k, dtype=torch.bool, device=dev)
        base = (torch.arange(B, device=dev) * k)[:, None]
        for _ in range(max_len):
            logp = F.log_softmax(self.decode(seqs, mem, keep)[:, -1].float(), -1)
            logp[:, PAD] = -1e9
            logp[:, BOS] = -1e9
            logp[done] = -1e9
            logp[done, PAD] = 0                                # a finished beam just waits
            top, idx = (scores.view(-1, 1) + logp).view(B, k * V).topk(k, 1)
            sel = (base + idx // V).view(-1)
            tok = (idx % V).view(-1)
            seqs = torch.cat([seqs[sel], tok[:, None]], 1)
            done = done[sel] | (tok == EOS)
            scores = top
            if done.all():
                break
        return seqs.view(B, k, -1)[:, :, 1:]


def n_params(model):
    return sum(p.numel() for p in model.parameters())
