"""The Newborn race, first look: one seed, one unseen language.

Stages (each one is skipped when its output file already exists, so the same
command resumes a stopped run):
  1 data        Wikipedia bytes for the training languages and the unseen ones
  2 baselines   Kneser-Ney and PPMd on the unseen language (CPU, in the background)
  3 newborn     train on lives whose byte values are shuffled afresh every life
  4 read        the Newborn reads Finnish once, no gradient; scored at each N
  5 knower      the same network trained on the same lives with normal bytes
  6 opponents   the Knower fine-tuned (tuned on validation) and reading in context
  7 report      results.json, RESULTS.md, curve.png

See PREREG.md for what was fixed before the run.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D                      # noqa: E402
from model import Cfg, Model          # noqa: E402

LN2 = math.log(2)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def autocast(dev):
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")


def save_json(obj, path):
    json.dump(obj, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)


# ----------------------------------------------------------------- training

def is_matrix(n, p):
    """Weights that get weight decay: matrices, but not the symbol tables."""
    return p.dim() >= 2 and not n.startswith(("emb", "kemb"))


def lr_at(step, total, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    if not total:
        return a.lr
    p = min(1.0, (step - a.warmup) / max(1, total - a.warmup))
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def train(mode, a, dev, total=None):
    final = f"{a.out}/final_{mode}.pt"
    if os.path.exists(final):
        return torch.load(final, map_location="cpu", weights_only=False)
    seed = a.seed * 1000 + (1 if mode == "newborn" else 2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    meta = json.load(open(f"{a.data}/meta.json"))
    langs = sorted(meta["train"])
    texts = [np.load(f"{a.data}/train/{l}.npy") for l in langs]
    w = np.sqrt([len(t) for t in texts])
    w = w / w.sum()
    cfg = Cfg(vocab=256 if mode == "newborn" else 512, d=a.d, n_layer=a.layers, n_head=a.heads,
              mem_at=tuple(a.mem_at), mem_heads=a.mem_heads, mem_dk=a.mem_dk, mem_dv=a.mem_dk,
              mem_n=a.mem_n, seg=a.seg, topk=a.topk, blk=a.blk)
    model = Model(cfg).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    decay = [p for n, p in model.named_parameters() if is_matrix(n, p)]
    rest = [p for n, p in model.named_parameters() if not is_matrix(n, p)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": rest, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    B, T = a.batch, a.seg
    raw = torch.zeros(B, a.life_max, dtype=torch.uint8, device=dev)    # what each life has read so far
    m = torch.zeros(B, dtype=torch.long, device=dev)
    rows_ix = torch.arange(B, device=dev)[:, None]
    win_ix = torch.arange(T, device=dev)[None, :]
    lang = np.zeros(B, int)
    start = np.zeros(B, int)
    length = np.zeros(B, int)
    pos = np.zeros(B, int)
    maps = torch.arange(256, device=dev)[None, :].repeat(B, 1)

    def new_life(b, first=False):
        l = int(rng.choice(len(texts), p=w))
        n = len(texts[l])
        lo = 1 if first else a.life_min // T
        L = T * int(rng.integers(lo, a.life_max // T + 1))
        L = min(L, ((n - 2) // T) * T)
        lang[b], length[b], pos[b] = l, L, 0
        start[b] = int(rng.integers(0, n - L - 1))

    for b in range(B):
        new_life(b, first=True)
    step, elapsed0, curve = 0, 0.0, []
    ck = f"{a.out}/ckpt_{mode}.pt"
    if os.path.exists(ck):
        c = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        step, total, elapsed0, curve = c["step"], c["total"], c["elapsed"], c["curve"]
        log(f"{mode}: resumed at step {step}")
    log(f"{mode}: {npar / 1e6:.1f}M parameters, {len(texts)} languages, batch {B} lives x {T} bytes, "
        f"lives {a.life_min}-{a.life_max} bytes" + (f", {total} steps" if total else f", budget {a.hours} h"))
    edges = [4096, 16384, 65536]
    names = ["<4k", "4-16k", "16-64k", "64k+"]
    acc = np.zeros((4, 2))
    t0 = time.time()
    t_meas = None
    last = t0
    model.train()
    while total is None or step < total:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, a)
        x = np.stack([texts[lang[b]][start[b] + pos[b]:start[b] + pos[b] + T + 1] for b in range(B)])
        xr = torch.from_numpy(x).to(dev)
        if mode == "newborn":      # new symbols for every life at every step
            maps = torch.rand(B, 256, device=dev).argsort(1)
        x = maps.gather(1, xr.long())
        Mc = int(m.max())
        mem = model.index(maps.gather(1, raw[:, :Mc].long()), m) if Mc else None
        with autocast(dev):
            h = model(x[:, :-1], mem, tail=True)
            lg = model.logits(h)
        lt = F.cross_entropy(lg.float().reshape(-1, cfg.vocab), x[:, 1:].reshape(-1), reduction="none").view(B, T)
        loss = lt.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        rows = lt.detach().mean(1).cpu().numpy() / LN2
        for b in range(B):
            k = int(np.searchsorted(edges, pos[b], side="right"))
            acc[k] += (rows[b], 1)
        raw[rows_ix, m[:, None] + win_ix] = xr[:, :T]
        m += T
        pos += T
        ended = [b for b in range(B) if pos[b] >= length[b]]
        if ended:
            m[torch.tensor(ended, device=dev)] = 0
            for b in ended:
                new_life(b)
        step += 1
        if not math.isfinite(loss.item()):
            sys.exit(f"{mode}: loss is not finite at step {step}; stopping")
        if total is None:
            if t_meas is None:
                if step >= a.meas0:
                    t_meas, s_meas = time.time(), step
            elif step - s_meas >= a.meas1 - a.meas0:
                rate = (step - s_meas) / (time.time() - t_meas)
                left = a.hours * 3600 - elapsed0 - (time.time() - t0)
                total = max(step + 1, step + int(left * rate))
                log(f"{mode}: measured {rate:.2f} steps/s = {rate * B * T / 1e3:.0f}k bytes/s; "
                    f"training will be {total} steps = {total * B * T / 1e9:.2f}B bytes")
        if step % a.log_every == 0 or step == total:
            now = time.time()
            el = elapsed0 + now - t0
            rate = a.log_every / (now - last)
            last = now
            by = acc[:, 0] / np.maximum(acc[:, 1], 1)
            allb = acc[:, 0].sum() / max(acc[:, 1].sum(), 1)
            eta = f", {(total - step) / rate / 3600:.2f} h left" if total else ""
            log(f"{mode} step {step}/{total or '?'} bits/byte {allb:.3f} | by bytes read in the life: "
                + ", ".join(f"{n} {v:.2f}" for n, v, c in zip(names, by, acc[:, 1]) if c)
                + f" | {rate * B * T / 1e3:.0f}k bytes/s, {el / 3600:.2f} h in{eta}")
            curve.append([step, float(allb)] + [float(v) for v in by])
            acc[:] = 0
        if step % a.ckpt_every == 0 and (total is None or step < total):
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "total": total,
                        "elapsed": elapsed0 + time.time() - t0, "curve": curve}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    res = {"model": model.state_dict(), "cfg": asdict(cfg), "total": total, "mode": mode, "curve": curve,
           "params": npar, "bytes_trained": total * B * T, "hours": (elapsed0 + time.time() - t0) / 3600}
    torch.save(res, final + ".tmp")
    os.replace(final + ".tmp", final)
    if os.path.exists(ck):
        os.remove(ck)
    return res


def load_model(res, dev):
    model = Model(Cfg(**{**res["cfg"], "mem_at": tuple(res["cfg"]["mem_at"])})).to(dev)
    model.load_state_dict(res["model"])
    return model.eval()


# --------------------------------------------------------------- evaluation

@torch.no_grad()
def read_stream(model, s, allowed, dev, want_bits=True):
    """Read s once, left to right, with no gradient. Returns the memory and
    the cost in bits of every byte given everything before it."""
    T = model.cfg.seg
    n = len(s)
    mem = model.index(allowed[s][None])
    bits = torch.zeros(n, device=dev)
    if not want_bits:
        return mem, bits
    w = model.emb.weight[allowed]
    for p in range(0, n, T):
        with autocast(dev):
            h = model(allowed[s[p:p + T]][None], mem, m=torch.tensor([p], device=dev), tail=True)
        y = s[p + 1:p + T + 1]
        if len(y):
            bits[p + 1:p + 1 + len(y)] = F.cross_entropy(F.linear(h[0, :len(y)], w).float(), y, reduction="none") / LN2
    return mem, bits


@torch.no_grad()
def score(model, W, allowed, dev, bank=None, N=0, topk=None, g=10, per_window=False):
    """Mean bits per byte over bytes 1..L-1 of each window in W [n, L]."""
    tot, cnt, each = 0.0, 0, []
    w = model.emb.weight[allowed]
    for i in range(0, len(W), g):
        ww = W[i:i + g]
        m = torch.full((len(ww),), N, device=dev) if bank is not None else None
        with autocast(dev):
            h = model(allowed[ww[:, :-1]], bank, m=m, tail=False, topk=topk)
        lg = F.linear(h, w).float()
        ce = F.cross_entropy(lg.reshape(-1, 256), ww[:, 1:].reshape(-1), reduction="none").view(len(ww), -1) / LN2
        each += ce.mean(1).tolist()
        tot += ce.sum().item()
        cnt += ww[:, 1:].numel()
    return each if per_window else tot / cnt


def bin_curve(bits, edges):
    b = bits.cpu().numpy()
    return [float(b[(edges[i - 1] if i else 1):e].mean()) for i, e in enumerate(edges)]


def preq_edges(n):
    e = [256]
    while e[-1] * 2 <= n:
        e.append(e[-1] * 2)
    return e


def eval_reader(model, allowed, S, Vw, Tw, sizes, ks, dev, tag):
    t0 = time.time()
    bank, bits = read_stream(model, S, allowed, dev)
    out = {"read_seconds": time.time() - t0, "preq_edges": preq_edges(len(S)),
           "preq": bin_curve(bits, preq_edges(len(S))), "by_N": {}}
    for N in [0] + sizes:
        kk = ks if N else ks[:1]
        v = {k: score(model, Vw, allowed, dev, bank, N, k) for k in kk}
        k = min(v, key=v.get)
        tw = score(model, Tw, allowed, dev, bank, N, k, per_window=True)
        t = float(np.mean(tw))
        out["by_N"][str(N)] = {"k": k, "val": v[k], "test": t, "val_by_k": {str(q): x for q, x in v.items()},
                               "test_windows": tw}
        log(f"{tag} after reading {N}: test {t:.3f} bits/byte (val {v[k]:.3f}, k {k})")
    del bank
    return out


def eval_streams(model, lang, a, dev, gen, fresh_perm):
    p = f"{a.data}/preq/{lang}.npy"
    if not os.path.exists(p):
        return None
    X = torch.from_numpy(np.load(p)).to(dev).long()
    rows = []
    for s in X:
        allowed = torch.randperm(256, generator=gen).to(dev) if fresh_perm else torch.arange(256, device=dev)
        bank, bits = read_stream(model, s, allowed, dev)
        rows.append(bin_curve(bits, preq_edges(len(s))))
        del bank
    return {"edges": preq_edges(X.shape[1]), "bits": [float(v) for v in np.mean(rows, 0)], "streams": len(rows)}


def finetune(model, state, S, Vw, allowed, dev, what, lr, seed, a):
    """Train on all of S (already cut to S[:N]); the stopping step is the one
    with the best validation score, which is generous to this opponent."""
    model.load_state_dict(state)
    model.cfg.drop = 0.1
    model.train()
    for n, p in model.named_parameters():
        p.requires_grad_(what == "full" or n in ("emb.weight", "kemb.weight"))
    decay = [p for n, p in model.named_parameters() if p.requires_grad and is_matrix(n, p)]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and not is_matrix(n, p)]
    groups = [{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    N = len(S)
    L = min(model.cfg.seg + 1, N)
    ar = torch.arange(L, device=dev)
    w_idx = allowed
    model.eval()
    best_v, best_state, best_step, since, step = score(model, Vw, allowed, dev, g=48), state, 0, 0, 0
    model.train()
    while step < a.ft_max_steps:
        step += 1
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, step / 20)
        off = torch.randint(0, N - L + 1, (a.ft_batch,), generator=gen).to(dev)
        ww = S[off[:, None] + ar]
        with autocast(dev):
            h = model(w_idx[ww[:, :-1]])
            lg = F.linear(h, model.emb.weight[w_idx])
        loss = F.cross_entropy(lg.float().reshape(-1, 256), ww[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if (step <= 50 and step % 5 == 0) or (50 < step <= 400 and step % 20 == 0) or step % 100 == 0:
            model.eval()
            v = score(model, Vw, allowed, dev, g=48)
            model.train()
            if v < best_v - 1e-4:
                best_v, best_step, since = v, step, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                since += 1
                if since >= a.ft_patience and step >= 30:
                    break
    model.cfg.drop = 0.0
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    return best_v, best_state, best_step


def eval_knower(model, res, S, Vw, Tw, sizes, ks, dev, a, path):
    out = json.load(open(path)) if os.path.exists(path) else {}
    raw = torch.arange(256, device=dev)
    fresh = 256 + torch.randperm(256, generator=torch.Generator().manual_seed(a.seed + 7)).to(dev)
    base = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if "read" not in out:
        out["read"] = eval_reader(model, raw, S, Vw, Tw, sizes, ks, dev, "knower reading, normal bytes")
        save_json(out, path)
    # fresh symbols start from the average trained embedding plus a little noise
    gen = torch.Generator().manual_seed(a.seed + 8)
    fresh_state = dict(base)
    for name in ("emb.weight", "kemb.weight"):
        e = base[name]
        fresh_state[name] = e.clone()
        fresh_state[name][256:] = (e[:256].mean(0, keepdim=True)
                                   + 0.5 * e[:256].std() * torch.randn(256, e.shape[1], generator=gen).to(e))
    zero = score(model, Tw, raw, dev)
    out["zero_shot_normal_bytes"] = zero
    for arm in ("ft_fresh", "ft_normal"):
        out.setdefault(arm, {})
    out.setdefault("ft_normal_plus_memory", {})
    for N in sizes:
        key = str(N)
        SN = S[:N]
        if key not in out["ft_fresh"]:
            t0 = time.time()
            runs, best = [], (float("inf"), None, "")
            stage1 = (float("inf"), None, "")
            for lr in (3e-3, 1e-2, 3e-2):
                v, st, steps = finetune(model, fresh_state, SN, Vw, fresh, dev, "emb", lr, a.seed, a)
                runs.append({"config": f"embeddings only, lr {lr:g}", "val": v, "steps": steps})
                if v < stage1[0]:
                    stage1 = (v, st, runs[-1]["config"])
            best = stage1
            for lr in (1e-4, 3e-4, 1e-3):
                v, st, steps = finetune(model, fresh_state, SN, Vw, fresh, dev, "full", lr, a.seed, a)
                runs.append({"config": f"all weights, lr {lr:g}", "val": v, "steps": steps})
                if v < best[0]:
                    best = (v, st, runs[-1]["config"])
            for lr in (1e-4, 3e-4):
                v, st, steps = finetune(model, stage1[1], SN, Vw, fresh, dev, "full", lr, a.seed, a)
                runs.append({"config": f"embeddings first, then all weights, lr {lr:g}", "val": v, "steps": steps})
                if v < best[0]:
                    best = (v, st, runs[-1]["config"])
            model.load_state_dict(best[1])
            t = score(model, Tw, fresh, dev)
            out["ft_fresh"][key] = {"val": best[0], "test": t, "config": best[2], "runs": runs,
                                    "seconds": time.time() - t0}
            log(f"fine-tuning, new symbols, N={N}: test {t:.3f} bits/byte ({best[2]}; {time.time() - t0:.0f} s)")
            save_json(out, path)
        if key not in out["ft_normal"]:
            t0 = time.time()
            runs, best = [], (float("inf"), None, "")
            for lr in (3e-5, 1e-4, 3e-4, 1e-3):
                v, st, steps = finetune(model, base, SN, Vw, raw, dev, "full", lr, a.seed, a)
                runs.append({"config": f"all weights, lr {lr:g}", "val": v, "steps": steps})
                if v < best[0]:
                    best = (v, st, runs[-1]["config"])
            model.load_state_dict(best[1])
            t = score(model, Tw, raw, dev)
            out["ft_normal"][key] = {"val": best[0], "test": t, "config": best[2], "runs": runs,
                                     "seconds": time.time() - t0}
            log(f"fine-tuning, normal bytes, N={N}: test {t:.3f} bits/byte ({best[2]}; {time.time() - t0:.0f} s)")
            # the same fine-tuned weights, now also reading S[:N] into memory
            bank, _ = read_stream(model, SN, raw, dev, want_bits=False)
            v = {k: score(model, Vw, raw, dev, bank, N, k) for k in ks}
            k = min(v, key=v.get)
            t2 = score(model, Tw, raw, dev, bank, N, k)
            del bank
            out["ft_normal_plus_memory"][key] = {"val": v[k], "test": t2, "k": k}
            log(f"fine-tuning + memory, normal bytes, N={N}: test {t2:.3f} bits/byte")
            save_json(out, path)
    model.load_state_dict(base)
    return out


# ------------------------------------------------------------------- report

def verdict(R, a):
    nb = R.get("newborn", {}).get("by_N", {})
    bl = R.get("baselines") or {}
    kn, ppm = bl.get("kn", {}), bl.get("ppmd", {})
    ft = (R.get("knower") or {}).get("ft_fresh", {})
    lines = []
    kN = str(a.kill_kn)
    if nb and not kn:
        lines.append("Kneser-Ney numbers are missing, so kill line 1 cannot be judged yet")
    if kN in nb and kN in kn:
        ok = nb[kN]["test"] < kn[kN]["test"]
        lines.append(f"Kill line 1 (Newborn must beat Kneser-Ney at {kN}): Newborn {nb[kN]['test']:.3f} vs "
                     f"Kneser-Ney {kn[kN]['test']:.3f} bits/byte -> {'PASSED' if ok else 'KILLED'}")
    if ft:
        early = [n for n in ft if int(n) < a.kill_ft and n in nb]
        passed = [n for n in early if ft[n]["test"] < nb[n]["test"]]
        lines.append(f"Kill line 2 (fine-tuning in new symbols must not pass the Newborn before {a.kill_ft}): "
                     + (f"KILLED, fine-tuning is ahead at N = {', '.join(passed)}" if passed
                        else f"PASSED at N = {', '.join(early)}"))
        every = [n for n in nb if n != "0" and n in ft and n in kn and n in ppm]
        ahead = bool(every) and all(nb[n]["test"] < min(ft[n]["test"], kn[n]["test"], ppm[n]["test"]) for n in every)
        lines.append("Win line (ahead of Kneser-Ney, PPMd and fine-tuning in new symbols at every N): "
                     + ("MET" if ahead else "NOT MET" if every else "cannot be judged, an opponent is missing"))
        cross = [n for n in nb if n != "0" and n in ft and ft[n]["test"] < nb[n]["test"]]
        if cross:
            lines.append(f"Fine-tuning in new symbols first overtakes the Newborn at N = {cross[0]}")
    return lines


def report(a):
    R = {}
    for name in ("baselines", "newborn", "knower", "streams", "pflm"):
        p = f"{a.out}/{name}.json"
        if os.path.exists(p):
            R[name] = json.load(open(p))
    R["verdict"] = verdict(R, a)
    R["first_look"] = "one seed, one language: a reason to continue or stop, not a result"
    save_json(R, f"{a.out}/results.json")
    cols = [("Newborn, reads once", lambda n: R.get("newborn", {}).get("by_N", {}).get(n)),
            ("Kneser-Ney", lambda n: (R.get("baselines") or {}).get("kn", {}).get(n)),
            ("PPMd", lambda n: (R.get("baselines") or {}).get("ppmd", {}).get(n)),
            ("Fine-tuned, new symbols", lambda n: (R.get("knower") or {}).get("ft_fresh", {}).get(n)),
            ("Fine-tuned, normal bytes", lambda n: (R.get("knower") or {}).get("ft_normal", {}).get(n)),
            ("Fine-tuned + memory", lambda n: (R.get("knower") or {}).get("ft_normal_plus_memory", {}).get(n)),
            ("Knower, reads once", lambda n: (R.get("knower") or {}).get("read", {}).get("by_N", {}).get(n)),
            ("PFLM (published model)", lambda n: (R.get("pflm") or {}).get("static", {}).get(n))]
    Ns = ["0"] + [str(s) for s in a.sizes]
    md = ["# Newborn race, first look (one seed, one unseen language: Finnish)", "",
          "Bits per byte on held-out Finnish after reading N bytes. Lower is better. 8.000 is knowing nothing.", "",
          "| N bytes read | " + " | ".join(c[0] for c in cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for n in Ns:
        cells = []
        for _, f in cols:
            v = f(n)
            cells.append(f"{v['test']:.3f}" if v else "")
        md.append(f"| {n} | " + " | ".join(cells) + " |")
    md += [""] + [f"- {l}" for l in R["verdict"]] + [""]
    pst = (R.get("pflm") or {}).get("static")
    if pst:
        md += ["PFLM is slow to score at large N, so it was scored on the first windows only. On those same windows:", ""]
        for n, d in pst.items():
            tw = R.get("newborn", {}).get("by_N", {}).get(n, {}).get("test_windows")
            if tw:
                md.append(f"- N={n}: PFLM {d['test']:.3f}, Newborn {float(np.mean(tw[:d['windows']])):.3f} "
                          f"({d['windows']} windows)")
        md.append("")
    st = R.get("streams")
    if st:
        md += ["## Read-once curves (protocol of arXiv 2610.05879: cost of each byte given all bytes before it)", ""]
        for lang, d in st.items():
            md += [f"**{lang}**, mean bits per byte inside each bin ending at:", "",
                   "| bytes | " + " | ".join(str(e) for e in d["edges"]) + " |", "|" + "---|" * (len(d["edges"]) + 1)]
            for who in ("newborn", "knower", "ppmd"):
                if d.get(who):
                    md.append(f"| {who} | " + " | ".join(f"{v:.2f}" for v in d[who]) + " |")
            pf = (R.get("pflm") or {}).get("streams", {}).get(lang)
            if pf:
                md.append("| PFLM (published model) | " + " | ".join(f"{v:.2f}" for v in pf["bits"]) + " |")
            md.append("")
    open(f"{a.out}/RESULTS.md", "w").write("\n".join(md))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for name, f in cols:
            pts = [(int(n), f(n)["test"]) for n in Ns[1:] if f(n)]
            if pts:
                ax.plot(*zip(*pts), marker="o", label=name, linewidth=2.5 if name.startswith("Newborn") else 1.3)
        ax.set_xscale("log")
        ax.set_xlabel("bytes of Finnish read")
        ax.set_ylabel("bits per byte on held-out Finnish")
        ax.set_title("Newborn race, first look (one seed)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{a.out}/curve.png", dpi=150)
    except Exception as e:  # the plot is a convenience; never lose the numbers over it
        log(f"plot skipped: {e}")
    log("report written: RESULTS.md, results.json")
    for l in R["verdict"]:
        log("VERDICT " + l)
    return R


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=f"{here}/runs/first_look")
    ap.add_argument("--data", default=None)
    ap.add_argument("--fake", action="store_true", help="tiny made-up languages, for testing the code only")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hours", type=float, default=2.5, help="training time for each of the two models")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seg", type=int, default=1024)
    ap.add_argument("--life_min", type=int, default=49152)
    ap.add_argument("--life_max", type=int, default=131072)
    ap.add_argument("--d", type=int, default=448)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--mem_at", type=int, nargs="+", default=[2, 5])
    ap.add_argument("--mem_heads", type=int, default=4)
    ap.add_argument("--mem_dk", type=int, default=32)
    ap.add_argument("--mem_n", type=int, default=16)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--blk", type=int, default=32)
    ap.add_argument("--ks", type=int, nargs="+", default=[64, 256])
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--meas0", type=int, default=200)
    ap.add_argument("--meas1", type=int, default=400)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 3000, 10000, 30000, 100000, 300000, 1000000])
    ap.add_argument("--kill_kn", type=int, default=100000)
    ap.add_argument("--kill_ft", type=int, default=30000)
    ap.add_argument("--ft_batch", type=int, default=16)
    ap.add_argument("--ft_max_steps", type=int, default=6000)
    ap.add_argument("--ft_patience", type=int, default=6)
    ap.add_argument("--keep_going", action="store_true", help="run the Knower even if kill line 1 already fell")
    ap.add_argument("--no_pflm", action="store_true")
    a = ap.parse_args()
    a.data = a.data or f"{a.out}/data"
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        log(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    save_json(vars(a), f"{a.out}/args.json")

    # 1 data
    if a.fake:
        if not os.path.exists(f"{a.data}/meta.json"):
            D.prepare_fake(a.data)
    else:
        D.prepare(a.data)

    # 2 baselines, on the CPU while the GPU trains
    bl = None
    if not os.path.exists(f"{a.out}/baselines.json"):
        bl = subprocess.Popen([sys.executable, f"{here}/baselines.py", a.data, f"{a.out}/baselines.json", str(a.seg),
                               ",".join(map(str, a.sizes))], stdout=open(f"{a.out}/baselines.log", "w"),
                              stderr=subprocess.STDOUT)

    S = torch.from_numpy(np.load(f"{a.data}/fi_S.npy")).to(dev).long()
    Vw = torch.from_numpy(np.load(f"{a.data}/fi_V.npy")).to(dev).long().view(-1, a.seg)
    Tw = torch.from_numpy(np.load(f"{a.data}/fi_T.npy")).to(dev).long().view(-1, a.seg)
    a.sizes = [n for n in a.sizes if n <= len(S)]
    stream_langs = [D.TEST] + D.DEV + D.REF
    sp = f"{a.out}/streams.json"
    streams = json.load(open(sp)) if os.path.exists(sp) else {}

    # 3 + 4 Newborn
    nb = train("newborn", a, dev, a.steps)
    if not os.path.exists(f"{a.out}/newborn.json"):
        model = load_model(nb, dev)
        perm = torch.randperm(256, generator=torch.Generator().manual_seed(a.seed + 5)).to(dev)
        r = eval_reader(model, perm, S, Vw, Tw, a.sizes, a.ks, dev, "newborn")
        r.update(params=nb["params"], bytes_trained=nb["bytes_trained"], hours=nb["hours"], train_curve=nb["curve"])
        save_json(r, f"{a.out}/newborn.json")
        gen = torch.Generator().manual_seed(a.seed + 6)
        for lang in stream_langs:
            e = eval_streams(model, lang, a, dev, gen, True)
            if e:
                streams.setdefault(lang, {"edges": e["edges"]})["newborn"] = e["bits"]
        save_json(streams, sp)
        del model
    if bl is not None:
        log("waiting for the Kneser-Ney and PPMd baselines to finish")
        bl.wait()
    if not os.path.exists(f"{a.out}/baselines.json"):
        log("BASELINES FAILED, see baselines.log")
    R = report(a)
    killed = any("Kill line 1" in l and "KILLED" in l for l in R["verdict"])
    if killed and not a.keep_going:
        log("Kill line 1 fell, so the Knower stages are skipped (add --keep_going to run them anyway).")
        log("DONE")
        return

    # 5 + 6 Knower, same number of steps
    kn = train("knower", a, dev, nb["total"])
    model = load_model(kn, dev)
    eval_knower(model, kn, S, Vw, Tw, a.sizes, a.ks, dev, a, f"{a.out}/knower.json")
    if any("knower" not in streams.get(l, {}) for l in stream_langs):
        for lang in stream_langs:
            e = eval_streams(model, lang, a, dev, None, False)
            if e:
                streams.setdefault(lang, {"edges": e["edges"]})["knower"] = e["bits"]
        save_json(streams, sp)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # PPMd on the same read-once streams
    from baselines import ppm_prequential
    for lang in stream_langs:
        p = f"{a.data}/preq/{lang}.npy"
        if os.path.exists(p) and "ppmd" not in streams.get(lang, {}):
            X = np.load(p)
            streams.setdefault(lang, {"edges": preq_edges(X.shape[1])})["ppmd"] = ppm_prequential(
                [x.tobytes() for x in X], preq_edges(X.shape[1]))
            save_json(streams, sp)
    report(a)

    # 7 the published model of the closest paper on the same streams (optional, cannot hurt the race)
    if not a.no_pflm and not a.fake and not os.path.exists(f"{a.out}/pflm.json"):
        log("running the published PFLM model on the same streams")
        rc = subprocess.call([sys.executable, f"{here}/pflm_ref.py", a.data, f"{a.out}/pflm.json", str(a.seg),
                              ",".join(map(str, a.sizes))],
                             stdout=open(f"{a.out}/pflm.log", "w"), stderr=subprocess.STDOUT)
        log("PFLM reference " + ("done" if rc == 0 else "FAILED (see pflm.log); the race itself is unaffected"))
        report(a)
    log("DONE")


if __name__ == "__main__":
    main()
