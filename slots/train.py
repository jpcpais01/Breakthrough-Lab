"""Slots kill test: arms A (dense), B (product-key memory, Adam values), C (Slots: 1/count values).
Rules in PREREG.md. One pass over the world's stream; exam accuracy by sightings bin.

python3 train.py --arm C --lr 3e-3 --beta 1.0 --seed 0 --out runs/C_s0.json
"""
import argparse, json, math, time, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import world

p = argparse.ArgumentParser()
p.add_argument("--arm", required=True, choices=["A", "B", "C"])
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--vmult", type=float, default=10.0)   # B: value lr = vmult * lr
p.add_argument("--beta", type=float, default=1.0)     # C: value step = beta / clamp(count, 1, cap)
p.add_argument("--cap", type=float, default=64.0)
p.add_argument("--fixkeys", type=int, default=0)   # follow-up: random keys, never trained
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--max_steps", type=int, default=0)
p.add_argument("--scale", type=int, default=1)
p.add_argument("--out", default="")
args = p.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)

D, L, H, FF, CTX, BS = 256, 4, 4, 1024, 128, 16
MEM_LAYER, NK, KD, TOPK = 2, 512, 128, 8

W = world.build(0, args.scale)
V = len(W["vocab"])
stream = torch.from_numpy(W["stream"])
nseq = (len(stream) - 1) // CTX
steps = nseq // BS
if args.max_steps:
    steps = min(steps, args.max_steps)


class Memory(nn.Module):
    def __init__(s):
        super().__init__()
        s.q = nn.Linear(D, 2 * KD, bias=False)
        s.qln = nn.LayerNorm(2 * KD)
        s.keys = nn.Parameter(torch.randn(2, NK, KD) / math.sqrt(KD))
        s.values = nn.EmbeddingBag(NK * NK, D, mode="sum", sparse=True)
        nn.init.normal_(s.values.weight, std=D ** -0.5)
        s.last = None

    def forward(s, x):
        B_, T_, _ = x.shape
        q = s.qln(s.q(x)).view(-1, 2, KD)
        s1 = q[:, 0] @ s.keys[0].T
        s2 = q[:, 1] @ s.keys[1].T
        v1, i1 = s1.topk(TOPK, -1)
        v2, i2 = s2.topk(TOPK, -1)
        allsc = (v1[:, :, None] + v2[:, None, :]).view(-1, TOPK * TOPK)
        sc, ci = allsc.topk(TOPK, -1)
        idx = i1.gather(1, ci // TOPK) * NK + i2.gather(1, ci % TOPK)
        w = sc.softmax(-1)
        s.last = (idx.detach(), w.detach())
        return s.values(idx, per_sample_weights=w).view(B_, T_, D)


class Block(nn.Module):
    def __init__(s, mem):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        s.qkv = nn.Linear(D, 3 * D, bias=False)
        s.proj = nn.Linear(D, D, bias=False)
        s.ff = Memory() if mem else nn.Sequential(nn.Linear(D, FF), nn.GELU(), nn.Linear(FF, D))

    def forward(s, x):
        B_, T_, _ = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B_, T_, 3, H, D // H).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.proj(a.transpose(1, 2).reshape(B_, T_, D))
        return x + s.ff(s.ln2(x))


class GPT(nn.Module):
    def __init__(s, mem):
        super().__init__()
        s.emb = nn.Embedding(V, D)
        s.pos = nn.Parameter(torch.zeros(CTX, D))
        s.blocks = nn.ModuleList([Block(mem and i == MEM_LAYER) for i in range(L)])
        s.lnf = nn.LayerNorm(D)
        s.head = nn.Linear(D, V, bias=False)
        nn.init.normal_(s.emb.weight, std=0.02)
        nn.init.normal_(s.pos, std=0.02)

    def forward(s, x):
        h = s.emb(x) + s.pos[: x.shape[1]]
        for b in s.blocks:
            h = b(h)
        return s.head(s.lnf(h))


model = GPT(args.arm != "A")
mem = model.blocks[MEM_LAYER].ff if args.arm != "A" else None
if args.fixkeys and mem is not None:
    mem.keys.requires_grad_(False)
dense = [p_ for n, p_ in model.named_parameters() if not n.endswith("values.weight") and p_.requires_grad]
opt = torch.optim.Adam(dense, lr=args.lr, betas=(0.9, 0.95))
vopt = None
if args.arm == "B":
    vopt = torch.optim.SparseAdam([mem.values.weight], lr=args.lr * args.vmult, betas=(0.9, 0.95))
count = torch.zeros(NK * NK) if args.arm == "C" else None
warm = max(1, int(0.02 * steps))


def lr_at(t):
    if t < warm:
        return (t + 1) / warm
    pr = (t - warm) / max(1, steps - warm)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * pr))


nparams = sum(p_.numel() for p_ in dense)
t0 = time.time()
log = []
model.train()
for t in range(steps):
    f = lr_at(t)
    for g in opt.param_groups:
        g["lr"] = args.lr * f
    if vopt:
        for g in vopt.param_groups:
            g["lr"] = args.lr * args.vmult * f
    base = torch.arange(t * BS, (t + 1) * BS) * CTX
    ix = base[:, None] + torch.arange(CTX + 1)[None]
    chunk = stream[ix]
    x, y = chunk[:, :-1], chunk[:, 1:]
    loss = F.cross_entropy(model(x).view(-1, V), y.reshape(-1))
    opt.zero_grad(set_to_none=True)
    if vopt:
        vopt.zero_grad(set_to_none=True)
    if mem is not None:
        mem.values.weight.grad = None
    loss.backward()
    opt.step()
    if vopt:
        vopt.step()
    if args.arm == "C":
        idx, w = mem.last
        count.index_add_(0, idx.reshape(-1), (w * w).reshape(-1))
        g = mem.values.weight.grad.coalesce()
        rows, gv = g.indices()[0], g.values()
        step = args.beta / count[rows].clamp(1.0, args.cap)
        with torch.no_grad():
            mem.values.weight.index_add_(0, rows, -step[:, None] * gv)
    if t % 100 == 0 or t == steps - 1:
        el = time.time() - t0
        log.append((t, round(loss.item(), 4), round(el, 1)))
        print(f"step {t}/{steps} loss {loss.item():.4f} {el:.0f}s", flush=True)
    if not math.isfinite(loss.item()):
        print("DIVERGED", flush=True)
        break

# exam
model.eval()
res = {}
items = []  # (split, k, attr, step of last sighting, correct)
with torch.no_grad():
    ex = W["exam"]
    for i in range(0, len(ex), 512):
        part = ex[i:i + 512]
        ml = max(len(e[0]) for e in part)
        xb = torch.zeros(len(part), ml, dtype=torch.long)
        last = torch.tensor([len(e[0]) - 1 for e in part])
        for j, e in enumerate(part):
            xb[j, : len(e[0])] = torch.from_numpy(e[0])
        pred = model(xb)[torch.arange(len(part)), last].argmax(-1)
        for j, e in enumerate(part):
            items.append((e[3], e[2], e[4], int(e[5]) // (BS * CTX), int(pred[j].item() == e[1])))
            key = f"{e[3]}|{e[2]}"
            r = res.setdefault(key, [0, 0])
            r[0] += int(pred[j].item() == e[1]); r[1] += 1
acc = {k: round(100 * a / n, 2) for k, (a, n) in sorted(res.items())}
out = {"args": vars(args), "steps": steps, "tokens": steps * BS * CTX, "dense_params": nparams,
       "seconds": round(time.time() - t0, 1), "final_loss": log[-1][1], "log": log, "acc": acc,
       "n": {k: n for k, (a, n) in res.items()},
       "items": [it for it in items if it[1] <= 4 and it[0] in ("bio", "test")]}
if args.arm == "C":
    out["slots_used"] = int((count > 0).sum())
if mem is not None and args.arm == "B":
    out["slots_used"] = None
print(json.dumps(acc))
if args.out:
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
