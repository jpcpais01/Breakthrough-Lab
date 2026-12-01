"""Syllabus core: train a fresh student on a textbook, measure teaching cost.

Teaching cost = training tokens processed before the student scores >= target
on a held-out exam. A textbook is a Python file with

    DECODE = {"marker": ";" or None, "reverse": bool}   # whitelisted answer reader
    def lesson(task, rng, tokens): return prompt, target  # tokens = tokens used so far
                                    # or (prompt, target, True) for a lesson cut off before its end

Rules enforced here, not by trust:
  * the exam always asks the task's canonical prompt;
  * the answer is read by splitting on one marker and optionally reversing, nothing else;
  * any lesson that touches a held-out exam item is rejected and resampled;
  * every training token is counted (prompt, target, BOS, EOS).
"""
import importlib.util, json, math, os, random, sys, time, zlib

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, BOS, EOS = 0, 1, 2
SPECIALS = ["<pad>", "<bos>", "<eos>"]


def stable_hash(s):
    return zlib.crc32(s.encode())


class Student(nn.Module):
    def __init__(self, vocab, max_len, d=96, layers=3, heads=4):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        block = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        t = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(t, device=x.device))
        causal = torch.triu(torch.full((t, t), float("-inf"), device=x.device), 1)
        return self.head(self.norm(self.blocks(h, mask=causal)))


def load_book(path):
    spec = importlib.util.spec_from_file_location("book_" + str(abs(hash(path))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert set(mod.DECODE) <= {"marker", "reverse"}
    return mod


def read_answer(out, decode):
    marker = decode.get("marker")
    if marker:
        out = out.split(marker)[-1]
    out = out.strip()
    return out[::-1] if decode.get("reverse") else out


def make_batch(task, book, rng, n, tokens, stats):
    xs, ms = [], []
    while len(xs) < n:
        prompt, target, *cut = book.lesson(task, rng, tokens)
        if task.leaks(prompt, target):
            stats["rejected"] += 1
            continue
        p, t = task.encode(prompt), task.encode(target)
        end = [] if cut and cut[0] else [EOS]  # a lesson may be cut off mid-derivation: then no ending is taught
        ids = [BOS] + p + t + end
        if len(ids) > task.max_len:
            stats["too_long"] += 1
            continue
        xs.append(ids)
        ms.append([0] * (1 + len(p)) + [1] * (len(t) + len(end)))
    width = max(len(x) for x in xs)
    x = torch.tensor([r + [PAD] * (width - len(r)) for r in xs])
    m = torch.tensor([r + [0] * (width - len(r)) for r in ms], dtype=torch.bool)
    return x, m


wrong = []  # a few wrong answers from the most recent exam, for diagnosis


@torch.no_grad()
def sit_exam(model, task, items, decode):
    seqs = [[BOS] + task.encode(task.prompt(p)) for p in items]
    start = [len(s) for s in seqs]
    done = [False] * len(seqs)
    while True:
        live = [i for i, d in enumerate(done) if not d and len(seqs[i]) < task.max_len]
        if not live:
            break
        width = max(len(seqs[i]) for i in live)
        x = torch.tensor([seqs[i] + [PAD] * (width - len(seqs[i])) for i in live])
        logits = model(x)
        for row, i in enumerate(live):
            nxt = int(logits[row, len(seqs[i]) - 1].argmax())
            if nxt in (EOS, PAD, BOS):
                done[i] = True
            else:
                seqs[i].append(nxt)
    right, out_len = 0, 0
    wrong.clear()
    for p, s, st in zip(items, seqs, start):
        out = task.decode(s[st:])
        out_len += len(s) - st
        ok = read_answer(out, decode) == task.answer(p)
        right += ok
        if not ok and len(wrong) < 6:
            wrong.append((task.prompt(p), out, task.answer(p)))
    return right / len(items), out_len / len(items)


def lr_at(step, mode, base=1e-3, warm=200):
    w = min(1.0, (step + 1) / warm)
    if mode == "isqrt":
        return base * w * math.sqrt(1000 / max(step, 1000))
    return base * w


def run(job):
    """job: dict(task, book, seed, cap, lr='const'|'ema'|'isqrt', d, layers, target, final, tag)"""
    import tasks
    torch.set_num_threads(1)
    seed = job["seed"]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    task = tasks.get(job["task"])
    book = load_book(job["book"])
    mode = job.get("lr", "const")
    target = job.get("target", 0.99)
    model = Student(len(task.vocab), task.max_len, job.get("d", 96), job.get("layers", 3))
    ema = None
    if mode == "ema":
        ema = Student(len(task.vocab), task.max_len, job.get("d", 96), job.get("layers", 3))
        ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    batch, every = job.get("batch", 64), job.get("eval_every", 100_000)
    tokens, step, next_eval, curve, t0 = 0, 0, every, [], time.time()
    stats = {"rejected": 0, "too_long": 0}
    reached, out_len = False, 0.0
    while tokens < job["cap"]:
        x, m = make_batch(task, book, rng, batch, tokens, stats)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, mode, job.get("base_lr", 1e-3))
        logits = model(x[:, :-1])
        loss = F.cross_entropy(logits[m[:, 1:]], x[:, 1:][m[:, 1:]])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        tokens += int((x != PAD).sum())
        if ema is not None:
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 0.01)
        if tokens >= next_eval:
            next_eval += every
            judge = ema if ema is not None else model
            judge.eval()
            acc, out_len = sit_exam(judge, task, task.val[:250], book.DECODE)
            if acc >= target:
                acc, out_len = sit_exam(judge, task, task.val, book.DECODE)
            judge.train()
            curve.append((tokens, round(acc, 4)))
            print(f"{job.get('tag','')} {os.path.basename(job['book'])} s{seed} tok {tokens/1e6:.2f}M acc {acc:.3f} loss {loss.item():.3f}", file=sys.stderr, flush=True)
            if acc >= target:
                reached = True
                break
    res = dict(job, reached=reached, tokens=tokens, steps=step, val_acc=curve[-1][1] if curve else 0.0,
               best_acc=max((a for _, a in curve), default=0.0), out_len=round(out_len, 1),
               seconds=round(time.time() - t0, 1), curve=curve, wrong=list(wrong), **stats)
    if job.get("final"):
        judge = ema if ema is not None else model
        judge.eval()
        res["final_exam_acc"], _ = sit_exam(judge, task, task.final, book.DECODE)
    return res


if __name__ == "__main__":
    # usage: python core.py jobs.json results.jsonl [workers]
    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    with ProcessPoolExecutor(workers) as pool:
        futs = [pool.submit(run, j) for j in jobs]
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # a broken textbook must not kill the batch
                print("JOB FAILED", repr(e), file=sys.stderr, flush=True)
                continue
            with open(out, "a") as fh:
                fh.write(json.dumps(r) + "\n")
    print("BATCH DONE", file=sys.stderr, flush=True)
