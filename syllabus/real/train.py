"""Real-text teaching cost on a GPU: one fresh student, one textbook, tokens until it passes the held-out exam.

Inherits the rules of core.py: fixed held-out exam with a canonical prompt, answer read after one marker, every
training token counted, loss on the target part of a lesson only, a lesson may be cut off (no ending taught).
Differences, all the same for every textbook:
  * real sub-word tokens (GPT-2 byte-pair encoding, restricted to the tokens the corpus uses);
  * a batch is filled to a fixed number of tokens, not a fixed number of lessons, so every textbook gets the same
    number of weight updates per training token whether its lessons are short or long;
  * the exam is sat on a geometric schedule (every 25% more tokens), mixed precision on the GPU.

Textbooks (ARMS):
  role        the winning format. No prose. Each first fact as its question cut off right after the fact, each second
              fact in the middle of a derivation about "someone", plus worked training questions  Q -> Y <ans> Z.
  prose_sent  the original Wikipedia sentence for each fact under its article title, plus the same worked questions.
  prose_par   the original Wikipedia paragraphs under their titles, plus the same worked questions.
  prose_quote the original sentences, and worked questions answered by reciting both sentences before the answer
              (the "chain of sentences" baseline of the invented worlds).

usage: python train.py --data d.json --arm role --seed 0 --cap 30e6 --out results.jsonl
"""
import argparse, json, os, random, sys, time

import torch
import torch.nn.functional as F
import tiktoken

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from core import Student  # noqa: E402

PAD, BOS, EOS, ANS = 0, 1, 2, 3
MAX_LEN = 384


def hidden(model, x):
    """The student of core.py up to its last layer norm. The vocabulary is large here, so the output layer is
    applied only at the positions that are needed (the scored ones in training, the last one in the exam)."""
    t = x.shape[1]
    h = model.tok(x) + model.pos(torch.arange(t, device=x.device))
    causal = torch.triu(torch.full((t, t), float("-inf"), device=x.device), 1)
    return model.norm(model.blocks(h, mask=causal))


class Task:
    def __init__(self, path):
        d = json.load(open(path, encoding="utf-8"))
        self.enc = tiktoken.get_encoding("gpt2")
        self.ids = d["vocab"]
        self.map = {t: i + 4 for i, t in enumerate(self.ids)}
        self.vocab = len(self.ids) + 4
        self.qs = d["questions"]
        self.train = [x for x in self.qs if x["split"] == "train"]
        rng = random.Random(2026)
        self.val = [x for x in self.qs if x["split"] == "val"]
        self.final = [x for x in self.qs if x["split"] == "final"]
        rng.shuffle(self.val), rng.shuffle(self.final)
        self.sent_units = sorted({u for x in self.qs for u in (x["u1"], x["u2"])})
        self.par_units = sorted({u for x in self.qs for u in x["p1"] + x["p2"]})
        self.by_pair = {}
        for x in self.train:
            self.by_pair.setdefault((x["r1"], x["r2"]), []).append(x)
        held = self.val + self.final
        # held-out subjects whose title happens to sit inside a training question: checked at lesson time (leak rule)
        self.inside = {x["id"]: [hq for hq in held if hq["t1"] in x["q"]] for x in self.train}
        self.inside = {k: v for k, v in self.inside.items() if v}
        self.rejected = 0
        self._cache = {}

    def e(self, text):
        if text not in self._cache:
            self._cache[text] = [self.map[t] for t in self.enc.encode(text)]
        return self._cache[text]

    def d(self, ids):
        return self.enc.decode([self.ids[i - 4] for i in ids if i >= 4])


# --- textbooks: lesson(task, rng) -> (prompt ids, target ids, cut)

def worked(task, x):
    return task.e(x["q"]), task.e(" " + x["e2"]) + [ANS] + task.e(" " + x["ans"]), False


def role(task, rng):
    u = rng.random()
    if u < 0.25:  # first fact, where a derivation starts: the question, cut off right after the fact
        x = rng.choice(task.qs)
        return task.e(x["q"]), task.e(" " + x["e2"]), True
    if u < 0.50:  # second fact, in the middle of a derivation about someone else
        x = rng.choice(task.qs)
        return task.e(x["q_some"]) + task.e(" " + x["e2"]) + [ANS], task.e(" " + x["ans"]), False
    return worked(task, rng.choice(task.train))


def role_v2(task, rng):
    """Follow-up G, written after test F failed. Two changes to `role`:
    the first-fact lesson is cut off after the answer marker instead of before it, and the second fact is shown in the
    middle of a derivation about a real other subject (a random teachable question with the same two relations)
    instead of the placeholder "someone". The prompt of that lesson is not true of the borrowed subject and is not
    scored; only the marker and the second fact are."""
    u = rng.random()
    if u < 0.25:
        x = rng.choice(task.qs)
        return task.e(x["q"]), task.e(" " + x["e2"]) + [ANS], True
    if u < 0.50:
        while True:
            x = rng.choice(task.qs)
            pool = task.by_pair.get((x["r1"], x["r2"]))
            if not pool:
                return task.e(x["q_some"]) + task.e(" " + x["e2"]), [ANS] + task.e(" " + x["ans"]), False
            o = rng.choice(pool)
            text = o["q"] + " " + x["e2"] + " " + x["ans"]
            if any(hq["ans"] in text for hq in task.inside.get(o["id"], ())):  # would show a held-out conclusion
                task.rejected += 1
                continue
            return task.e(o["q"]) + task.e(" " + x["e2"]), [ANS] + task.e(" " + x["ans"]), False
    return worked(task, rng.choice(task.train))


def prose_sent(task, rng):
    if rng.random() < 0.5:
        return [], task.e(rng.choice(task.sent_units)), False
    return worked(task, rng.choice(task.train))


def prose_par(task, rng):
    if rng.random() < 0.5:
        return [], task.e(rng.choice(task.par_units)), False
    return worked(task, rng.choice(task.train))


def prose_quote(task, rng):
    if rng.random() < 0.5:
        return [], task.e(rng.choice(task.sent_units)), False
    x = rng.choice(task.train)
    return task.e(x["q"]), task.e("\n" + x["u1"]) + task.e("\n" + x["u2"]) + [ANS] + task.e(" " + x["ans"]), False


ARMS = dict(role=role, role_v2=role_v2, prose_sent=prose_sent, prose_par=prose_par, prose_quote=prose_quote)
MAX_NEW = dict(role=72, role_v2=72, prose_sent=72, prose_par=72, prose_quote=340)


def make_batch(task, book, rng, budget, dev):
    xs, ms, n = [], [], 0
    while n < budget:
        p, t, cut = book(task, rng)
        ids = [BOS] + p + t + ([] if cut else [EOS])
        if len(ids) > MAX_LEN:
            continue
        xs.append(ids)
        ms.append([0] * (1 + len(p)) + [1] * (len(ids) - 1 - len(p)))
        n += len(ids)
    w = max(map(len, xs))
    x = torch.tensor([r + [PAD] * (w - len(r)) for r in xs], device=dev)
    m = torch.tensor([r + [0] * (w - len(r)) for r in ms], dtype=torch.bool, device=dev)
    return x, m, n


@torch.no_grad()
def sit_exam(model, task, items, max_new, dev, bs=128):
    """Greedy answers to the canonical questions. Returns accuracy and per-item detail."""
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(task.e(items[i]["q"])))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        seqs = [[BOS] + task.e(items[i]["q"]) for i in idx]
        start = [len(s) for s in seqs]
        done = [False] * len(seqs)
        for _ in range(max_new):
            live = [j for j, dn in enumerate(done) if not dn and len(seqs[j]) < MAX_LEN]
            if not live:
                break
            w = max(len(seqs[j]) for j in live)
            x = torch.tensor([seqs[j] + [PAD] * (w - len(seqs[j])) for j in live], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                last = torch.tensor([len(seqs[j]) - 1 for j in live], device=dev)
                logits = model.head(hidden(model, x)[torch.arange(len(live), device=dev), last])
            nxt = logits.argmax(-1).tolist()
            for j, t in zip(live, nxt):
                if t in (EOS, PAD, BOS):
                    done[j] = True
                else:
                    seqs[j].append(t)
        for j, i in enumerate(idx):
            out[i] = seqs[j][start[j]:]
    right, detail = 0, []
    for x, g in zip(items, out):
        k = len(g) - 1 - g[::-1].index(ANS) if ANS in g else -1
        ans = task.d(g[k + 1:]).strip() if k >= 0 else ""
        ok = ans == x["ans"].strip()
        right += ok
        detail.append((ok, x["second_fact_worked"], task.d(g[:k]).strip() == x["e2"] if k >= 0 else False, task.d(g)[:160], x))
    return right / len(items), detail


def breakdown(detail):
    def acc(rows):
        return round(sum(r[0] for r in rows) / len(rows), 4) if rows else None
    return dict(second_fact_worked=acc([r for r in detail if r[1]]), second_fact_only_taught=acc([r for r in detail if not r[1]]),
                first_step_right=round(sum(r[2] for r in detail) / len(detail), 4))


def run(job):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed = job["seed"]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    task = Task(job["data"])
    book = ARMS[job["arm"]]
    max_new = MAX_NEW[job["arm"]]
    model = Student(task.vocab, MAX_LEN, job["d"], job["layers"], job["heads"]).to(dev)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=job["lr"], weight_decay=0.01)
    target, budget, warm = job["target"], job["batch_tokens"], job["warmup"]
    tokens, step, next_eval, curve, t0 = 0, 0, job["first_eval"], [], time.time()
    reached, detail, loss = False, [], None
    while tokens < job["cap"]:
        x, m, n = make_batch(task, book, rng, budget, dev)
        for g in opt.param_groups:
            g["lr"] = job["lr"] * min(1.0, (step + 1) / warm)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits = model.head(hidden(model, x[:, :-1])[m[:, 1:]])
        loss = F.cross_entropy(logits.float(), x[:, 1:][m[:, 1:]])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        tokens += n
        if step % 20 == 0 and dev == "cuda":  # batches vary in shape; without this the allocator's cache creeps up to all 8 GB
            torch.cuda.empty_cache()
        if tokens >= next_eval or tokens >= job["cap"]:
            next_eval = max(next_eval * 1.25, tokens)
            model.eval()
            acc, detail = sit_exam(model, task, task.val[:250], max_new, dev)
            if acc >= target:
                acc, detail = sit_exam(model, task, task.val, max_new, dev)
            model.train()
            curve.append((tokens, round(acc, 4)))
            print(f"{job['arm']} s{seed} lr{job['lr']:g} tok {tokens/1e6:.2f}M acc {acc:.3f} loss {loss.item():.3f} "
                  f"{breakdown(detail)} {time.time()-t0:.0f}s mem {torch.cuda.max_memory_reserved()/2**30 if dev == 'cuda' else 0:.1f}G", file=sys.stderr, flush=True)
            if acc >= target:
                reached = True
                break
    res = dict(job, reached=reached, tokens=tokens, steps=step, params=params, val_acc=curve[-1][1], best_acc=max(a for _, a in curve),
               seconds=round(time.time() - t0, 1), curve=curve, last_breakdown=breakdown(detail),
               wrong=[(r[4]["q"], r[3], r[4]["ans"]) for r in detail if not r[0]][:6], rejected=task.rejected)
    model.eval()
    res["final_exam_acc"], fd = sit_exam(model, task, task.final, max_new, dev)
    res["final_breakdown"] = breakdown(fd)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap", type=float, default=30e6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--batch_tokens", type=int, default=2048)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--target", type=float, default=0.99)
    ap.add_argument("--first_eval", type=float, default=250e3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = run(vars(a))
    with open(a.out, "a") as fh:
        fh.write(json.dumps(r) + "\n")
    print("RUN DONE", a.arm, a.seed, "reached" if r["reached"] else "not reached", f"{r['tokens']/1e6:.2f}M", file=sys.stderr, flush=True)
