"""The gradient-descent contestant: a small GPT trained on the same words.

Standard practice, so that it is a fair opponent: subword tokens (BPE,
so it sees word endings and has no unknown words), tied embeddings,
pre-norm blocks, AdamW with warmup and cosine decay, dropout.

    python gpt.py time                       # speed only, no exam
    python gpt.py train --hours 3 --tag main
"""
import os
import sys
import json
import math
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D

BPE_VOCAB = 8000
ALPHABET = 256                # characters that get pieces of their own (see bpe)


# ---------------------------------------------------------------- tokens

def bpe(words, counts):
    """Train BPE on the training words (weighted by count). Cached."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    path = os.path.join(D.DATA, "bpe%d.json" % BPE_VOCAB)
    if os.path.exists(path):
        tok = Tokenizer.from_file(path)
        if tok.get_vocab_size() <= BPE_VOCAB:
            return tok
        print("the tokenizer kept in %s has %d pieces: its letters alone filled it, so it cut words into "
              "letters. Making it again." % (path, tok.get_vocab_size()), flush=True)
    tok = Tokenizer(models.BPE(unk_token="<unk>", end_of_word_suffix="</w>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    # A text with thousands of rare characters (all of Wikipedia) would fill the vocabulary with
    # single characters and leave no room for pieces of words. The 256 commonest characters keep
    # their own pieces; the others become <unk>.
    tr = trainers.BpeTrainer(vocab_size=BPE_VOCAB, special_tokens=["<unk>"], end_of_word_suffix="</w>",
                             limit_alphabet=ALPHABET)

    capped = np.minimum(np.asarray(counts, dtype=np.float64), 20000.0)
    scale = min(1.0, 1.5e7 / max(capped.sum(), 1.0))       # large texts: fewer copies, the same proportions

    def it():
        # each spelling as often as it occurs (capped: BPE only needs relative weights)
        for w, c in zip(words, capped):
            if c > 0:
                for _ in range(max(1, int(round(c * scale)))):
                    yield w
    tok.train_from_iterator(it(), tr)
    assert tok.get_vocab_size() <= BPE_VOCAB, "the tokenizer has %d pieces" % tok.get_vocab_size()
    tok.save(path)
    return tok


def Tokenizer_from(path):
    """The tokenizer kept in a file (made by bpe)."""
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)


def word_pieces(tok, words):
    """Subword ids of every spelling: flat array and offsets."""
    enc = tok.encode_batch(words)
    lens = np.array([len(e.ids) for e in enc], dtype=np.int64)
    off = np.zeros(len(words) + 1, dtype=np.int64)
    np.cumsum(lens, out=off[1:])
    flat = np.concatenate([np.asarray(e.ids, dtype=np.int32) for e in enc])
    return flat, off


def expand(fsym, flat, off):
    """Word-id stream -> subword-id stream, and for each subword whether it starts a word."""
    lens = (off[1:] - off[:-1])[fsym]
    total = int(lens.sum())
    out = np.empty(total, dtype=np.int32)
    first = np.zeros(total, dtype=bool)
    pos = np.zeros(len(fsym) + 1, dtype=np.int64)
    np.cumsum(lens, out=pos[1:])
    first[pos[:-1]] = True
    maxlen = int(lens.max())
    for j in range(maxlen):
        m = lens > j
        out[pos[:-1][m] + j] = flat[off[fsym[m]] + j]
    return out, first


# ---------------------------------------------------------------- model

class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)
        self.heads = heads
        self.drop = drop

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0.0)
        x = x + F.dropout(self.proj(a.transpose(1, 2).reshape(B, T, C)), self.drop, self.training)
        x = x + F.dropout(self.out(F.gelu(self.fc(self.ln2(x)))), self.drop, self.training)
        return x


class GPT(nn.Module):
    def __init__(self, vocab, d=256, layers=4, heads=4, ctx=128, drop=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.ctx = ctx
        self.drop = drop
        self.apply(self._init)
        for b in self.blocks:
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * layers))
            nn.init.normal_(b.out.weight, std=0.02 / math.sqrt(2 * layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        x = F.dropout(x, self.drop, self.training)
        for b in self.blocks:
            x = b(x)
        return self.ln(x) @ self.tok.weight.t()


# ---------------------------------------------------------------- exams

class Scorer:
    """The exam interface: score(word ids as spellings) -> log2 P of each word after the first."""

    def __init__(self, model, tok):
        self.model = model
        self.tok = tok
        self.cache = {}

    def pieces(self, w):
        p = self.cache.get(w)
        if p is None:
            p = self.tok.encode(w).ids
            self.cache[w] = p
        return p

    @torch.no_grad()
    def score_words(self, words):
        """log2 P of words[1:] given words[0], summed over each word's pieces."""
        ids, owner = [], []
        for i, w in enumerate(words):
            for p in self.pieces(w):
                ids.append(p)
                owner.append(i)
        ids = ids[-self.model.ctx:]
        owner = owner[-self.model.ctx:]
        dev = next(self.model.parameters()).device
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
        lp = F.log_softmax(self.model(x)[0].float(), dim=-1)
        got = lp[torch.arange(len(ids) - 1, device=dev), torch.tensor(ids[1:], device=dev)].cpu().numpy() / math.log(2)
        out = np.zeros(len(words))
        for j, o in enumerate(owner[1:]):
            out[o] += got[j]
        return out[1:]


@torch.no_grad()
def held_bits(model, toks, first, batch=32):
    """Bits per word on the held-out tail (sum of piece bits / number of words)."""
    model.eval()
    T = model.ctx
    half = T // 2
    total, n = 0.0, 0
    dev = next(model.parameters()).device
    starts = list(range(0, len(toks) - T - 1, half))
    for s in range(0, len(starts), batch):
        idx = np.stack([toks[a:a + T + 1] for a in starts[s:s + batch]])
        x = torch.from_numpy(idx[:, :-1].astype(np.int64)).to(dev)
        y = torch.from_numpy(idx[:, 1:].astype(np.int64)).to(dev)
        lp = F.log_softmax(model(x).float(), dim=-1).gather(2, y[:, :, None])[:, :, 0]
        # count only the second half of each window: every piece there has at least T/2 pieces of context
        total -= float(lp[:, half:].sum()) / math.log(2)
        for a in starts[s:s + batch]:
            n += int(first[a + 1 + half:a + 1 + T].sum())
    return total / n


def blimp(scorer, half):
    res = {}
    for name, pairs in D.blimp_pairs(half).items():
        ok = 0
        for good, bad in pairs:
            g = scorer.score_words(["."] + good).sum()
            b = scorer.score_words(["."] + bad).sum()
            ok += g > b
        res[name] = ok / len(pairs)
    res["MEAN"] = float(np.mean(list(res.values())))
    return res


@torch.no_grad()
def blimp_fast(model, tok, half, batch=512, sentences=False):
    """The same exam as blimp(), many sentences at a time (what a graphics card needs).

    A sentence's score is the log P of every piece after the opening full stop.
    sentences=True: also returns log2 P of every sentence (good, bad, good, bad, ...).
    """
    dev = next(model.parameters()).device
    cache = {}

    def enc(words):
        ids = []
        for w in words:
            p = cache.get(w)
            if p is None:
                p = tok.encode(w).ids
                cache[w] = p
            ids.extend(p)
        return ids[-model.ctx:]

    skip = len(enc(["."]))
    pairs = D.blimp_pairs(half)
    sents = []
    for name, ps in pairs.items():
        for good, bad in ps:
            sents.append(enc(["."] + good))
            sents.append(enc(["."] + bad))
    order = np.argsort([len(x) for x in sents], kind="stable")
    total = np.zeros(len(sents))
    for s in range(0, len(order), batch):
        sel = order[s:s + batch]
        L = max(len(sents[j]) for j in sel)
        ids = np.zeros((len(sel), L), dtype=np.int64)
        keep = np.zeros((len(sel), L - 1), dtype=bool)
        for r, j in enumerate(sel):
            ids[r, :len(sents[j])] = sents[j]
            keep[r, skip - 1:len(sents[j]) - 1] = True
        x = torch.from_numpy(ids[:, :-1]).to(dev)
        y = torch.from_numpy(ids[:, 1:]).to(dev)
        lp = F.log_softmax(model(x).float(), dim=-1).gather(2, y[:, :, None])[:, :, 0].double()
        total[sel] = (lp * torch.from_numpy(keep).to(dev)).sum(1).cpu().numpy()
    res, k = {}, 0
    for name, ps in pairs.items():
        ok = 0
        for _ in ps:
            ok += total[k] > total[k + 1]
            k += 2
        res[name] = ok / len(ps)
    res["MEAN"] = float(np.mean(list(res.values())))
    return (res, total / math.log(2)) if sentences else res


# ---------------------------------------------------------------- training

def load(n_words):
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts, n_words)
    counts = np.bincount(train, minlength=len(words))
    tok = bpe(words, counts) if n_words is None else bpe(words, np.bincount(D.split(fsym, starts)[0], minlength=len(words)))
    flat, off = word_pieces(tok, words)
    ttok, _ = expand(train, flat, off)
    htok, hfirst = expand(held, flat, off)
    return tok, ttok, htok, hfirst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("time", "train"))
    ap.add_argument("--words", type=int, default=None)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--minutes", type=float, default=0.0, help="instead of --hours")
    ap.add_argument("--device", default="auto", help="auto = the graphics card when there is one")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--steps", type=int, default=0, help="planned steps; 0 = measure speed and fill the hours")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--exam_at", type=float, nargs="*", default=[], help="also run BLiMP dev at these minutes")
    ap.add_argument("--seed", type=int, default=0, help="for the weights at the start and the order of the batches")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    card = dev.startswith("cuda")
    if card:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("graphics card: %s" % torch.cuda.get_device_name(0), flush=True)
    if a.minutes > 0:
        a.hours = a.minutes / 60.0

    tok, ttok, htok, hfirst = load(a.words)
    V = tok.get_vocab_size()
    model = GPT(V, a.d, a.layers, a.heads, a.ctx, a.drop).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print("pieces: train %d, held out %d, vocab %d | parameters %.2fM" % (len(ttok), len(htok), V, nparam / 1e6), flush=True)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    rng = np.random.RandomState(a.seed)
    T, B = a.ctx, a.batch

    ontensor = card or bool(os.environ.get("GPT_TENSOR_TEXT"))     # the second: to test this path without a card
    if ontensor:                                  # the text lives on the card, so a step waits for nothing
        gtok = torch.from_numpy(ttok).to(dev)
        span = torch.arange(T + 1, device=dev)
        gen = torch.Generator(device=dev)
        gen.manual_seed(a.seed)

    def batch():
        if ontensor:
            s = torch.randint(0, len(ttok) - T - 1, (B,), device=dev, generator=gen)
            idx = gtok[s[:, None] + span].long()
            return idx[:, :-1], idx[:, 1:]
        s = rng.randint(0, len(ttok) - T - 1, B)
        idx = np.stack([ttok[i:i + T + 1] for i in s]).astype(np.int64)
        return torch.from_numpy(idx[:, :-1]), torch.from_numpy(idx[:, 1:])

    def step(lr):
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = batch()
        with torch.autocast(device_type="cuda" if card else "cpu", dtype=torch.bfloat16, enabled=card):
            loss = F.cross_entropy(model(x).view(-1, V).float(), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss.item()

    model.train()
    t0 = time.time()
    if a.mode == "time":
        for i in range(12):
            l = step(1e-4)
            if i == 1:
                t1 = time.time()
        per = (time.time() - t1) / 10
        print("threads %d: %.3f s per step of %d pieces = %.0f pieces/s; one pass over the text = %.1f min"
              % (a.threads, per, B * T, B * T / per, len(ttok) / (B * T / per) / 60))
        return

    budget = a.hours * 3600
    total = a.steps
    if total == 0:
        for i in range(22):                       # measure, at a tiny rate
            step(a.lr * 0.01)
            if i == 1:
                t1 = time.time()
        per = (time.time() - t1) / 20
        total = int(0.97 * budget / per)
        print("%.3f s per step: planning %d steps = %.1f passes over the text" % (per, total, total * B * T / len(ttok)), flush=True)
    warm = max(100, total // 50)
    log = {"args": vars(a), "parameters": nparam, "planned_steps": total, "points": []}
    name = "gpt_%s" % a.tag
    exam_at = sorted(a.exam_at)
    run_loss, k = 0.0, 0
    paused = 0.0                                  # seconds spent on exams and on saving: not training time
    t0 = time.time()                              # the clock starts with the first planned step
    for i in range(total):
        lr = a.lr * (i + 1) / warm if i < warm else 0.5 * a.lr * (1 + math.cos(math.pi * (i - warm) / max(1, total - warm)))
        run_loss += step(lr)
        k += 1
        el = time.time() - t0 - paused
        due = exam_at and el >= exam_at[0] * 60
        if (i + 1) % 500 == 0 or i + 1 == total or due:
            if card:
                torch.cuda.synchronize()
                el = time.time() - t0 - paused
            tp = time.time()
            pt = {"step": i + 1, "minutes": el / 60, "passes": (i + 1) * B * T / len(ttok),
                  "train_bits_per_piece": run_loss / k / math.log(2)}
            run_loss, k = 0.0, 0
            if (i + 1) % 2000 == 0 or i + 1 == total or due:
                pt["held_bits_per_word"] = held_bits(model, htok[:60000], hfirst[:60000])
                torch.save(model.state_dict(), os.path.join(HERE, "runs", name + ".pt"))
            if due:
                exam_at.pop(0)
                model.eval()
                pt["blimp_dev"] = blimp_fast(model, tok, "dev")["MEAN"]
            model.train()
            log["points"].append(pt)
            print(json.dumps(pt), flush=True)
            json.dump(log, open(os.path.join(HERE, "runs", name + ".json"), "w"), indent=1)
            paused += time.time() - tp
    model.eval()
    log["minutes"] = (time.time() - t0 - paused) / 60
    log["device"] = dev
    log["held_bits_per_word"] = held_bits(model, htok, hfirst)
    log["blimp_dev"] = blimp_fast(model, tok, "dev")
    print("final: held-out %.3f bits/word, BLiMP dev %.4f" % (log["held_bits_per_word"], log["blimp_dev"]["MEAN"]), flush=True)
    json.dump(log, open(os.path.join(HERE, "runs", name + ".json"), "w"), indent=1)
    torch.save(model.state_dict(), os.path.join(HERE, "runs", name + ".pt"))


if __name__ == "__main__":
    main()
