"""Syllabus seed experiment: how much does the *explanation* change the cost of learning?

Same student, same exam, same skill (adding two numbers of 1-3 digits).
Only the textbook changes. We measure compute-to-competence: how many training
tokens a freshly initialised student must process before it scores >= 99% on a
held-out exam.

    python seed_gap.py                 # all textbooks, 3 seeds, prints a table
    python seed_gap.py --books plain   # one textbook

A "textbook" is a function (a, b) -> the text the student is asked to continue
after the canonical prompt "a+b=". The exam always gives the canonical prompt and
reads the final number through the textbook's declared decoder (identity or
digit-reversal only, so the decoder can never do the arithmetic).
"""
import argparse, json, math, random, sys, time
from concurrent.futures import ProcessPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = list("0123456789+=>|;\n") + ["<pad>"]
STOI = {c: i for i, c in enumerate(VOCAB)}
PAD = STOI["<pad>"]
MAX_LEN = 40


# ---------------------------------------------------------------- textbooks
def book_plain(a, b):
    return str(a + b)


def book_reverse(a, b):
    return str(a + b)[::-1]


def book_scratch(a, b):
    """Column-by-column worked solution, least significant digit first.
    Each step is  <digit a><digit b><carry in> > <sum digit><carry out> | , then ';' and the answer."""
    sa, sb = str(a)[::-1], str(b)[::-1]
    carry, steps = 0, []
    for i in range(max(len(sa), len(sb))):
        da = int(sa[i]) if i < len(sa) else 0
        db = int(sb[i]) if i < len(sb) else 0
        s = da + db + carry
        steps.append(f"{da}{db}{carry}>{s % 10}{s // 10}")
        carry = s // 10
    return "|".join(steps) + ";" + str(a + b)


BOOKS = {
    "plain": (book_plain, lambda s: s),
    "reverse": (book_reverse, lambda s: s[::-1]),
    "scratch": (book_scratch, lambda s: s.split(";")[-1]),
}


# ---------------------------------------------------------------- data
def is_exam(a, b):
    return (a * 1009 + b * 9176) % 10 == 0  # fixed 10% of all pairs, never trained on


def sample_number(rng):
    d = rng.randint(1, 3)
    return rng.randint(0 if d == 1 else 10 ** (d - 1), 10 ** d - 1)


def sample_pair(rng, exam):
    while True:
        a, b = sample_number(rng), sample_number(rng)
        if is_exam(a, b) == exam:
            return a, b


def encode(prompt, target):
    ids = [STOI[c] for c in prompt + target + "\n"]
    assert len(ids) <= MAX_LEN, (prompt, target)
    return ids, [0] * len(prompt) + [1] * (len(target) + 1)


def make_batch(rng, book, n):
    xs, ms = [], []
    for _ in range(n):
        a, b = sample_pair(rng, exam=False)
        ids, mask = encode(f"{a}+{b}=", book(a, b))
        xs.append(ids)
        ms.append(mask)
    width = max(len(x) for x in xs)  # pad only to the longest lesson in the batch
    xs = [x + [PAD] * (width - len(x)) for x in xs]
    ms = [m + [0] * (width - len(m)) for m in ms]
    return torch.tensor(xs), torch.tensor(ms, dtype=torch.bool)


# ---------------------------------------------------------------- student
class Student(nn.Module):
    def __init__(self, d=96, layers=3, heads=4):
        super().__init__()
        self.tok = nn.Embedding(len(VOCAB), d)
        self.pos = nn.Embedding(MAX_LEN, d)
        block = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(VOCAB))

    def forward(self, x):
        t = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(t, device=x.device))
        causal = torch.triu(torch.full((t, t), float("-inf"), device=x.device), 1)
        return self.head(self.norm(self.blocks(h, mask=causal)))


@torch.no_grad()
def exam_score(model, pairs, decoder, device):
    prompts = [f"{a}+{b}=" for a, b in pairs]
    seqs = [[STOI[c] for c in p] for p in prompts]
    done = [False] * len(seqs)
    for _ in range(MAX_LEN):
        live = [i for i, d in enumerate(done) if not d and len(seqs[i]) < MAX_LEN]
        if not live:
            break
        width = max(len(seqs[i]) for i in live)
        x = torch.tensor([seqs[i] + [PAD] * (width - len(seqs[i])) for i in live], device=device)
        logits = model(x)
        for row, i in enumerate(live):
            nxt = int(logits[row, len(seqs[i]) - 1].argmax())
            seqs[i].append(nxt)
            if nxt == STOI["\n"] or nxt == PAD:
                done[i] = True
    right = 0
    for (a, b), p, s in zip(pairs, prompts, seqs):
        out = "".join(VOCAB[t] for t in s[len(p):] if t != PAD).split("\n")[0]
        try:
            right += decoder(out) == str(a + b)
        except Exception:
            pass
    return right / len(pairs)


def run(job):
    name, seed, max_steps, batch, target, device = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    book, decoder = BOOKS[name]
    rng = random.Random(seed)
    exam_rng = random.Random(12345)  # the same exam for every textbook and seed
    exam = [sample_pair(exam_rng, exam=True) for _ in range(1000)]
    model = Student().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200))
    tokens, curve, t0 = 0, [], time.time()
    for step in range(1, max_steps + 1):
        x, m = make_batch(rng, book, batch)
        x, m = x.to(device), m.to(device)
        logits = model(x[:, :-1])
        loss = F.cross_entropy(logits[m[:, 1:]], x[:, 1:][m[:, 1:]])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        tokens += int((x != PAD).sum())
        if step % 100 == 0:
            model.eval()
            acc = exam_score(model, exam[:250], decoder, device)  # quick check
            if acc >= target:
                acc = exam_score(model, exam, decoder, device)  # confirm on the full exam
            model.train()
            print(f"{name} seed{seed} step {step} tokens {tokens} acc {acc:.3f}", file=sys.stderr, flush=True)
            curve.append((step, tokens, acc))
            if acc >= target:
                break
    hit = curve[-1][2] >= target
    return dict(book=name, seed=seed, reached=hit, steps=curve[-1][0], examples=curve[-1][0] * batch,
                tokens=curve[-1][1], final_acc=curve[-1][2], seconds=round(time.time() - t0, 1), curve=curve)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", nargs="+", default=list(BOOKS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--target", type=float, default=0.99)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="seed_gap_results.json")
    args = ap.parse_args()

    jobs = [(b, s, args.max_steps, args.batch, args.target, args.device) for b in args.books for s in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, jobs))
    json.dump(results, open(args.out, "w"))

    print(f"\nExam: 1000 held-out sums, target {args.target:.0%}, cap {args.max_steps} steps\n")
    print(f"{'textbook':<10}{'reached':>9}{'median examples':>18}{'median tokens':>16}{'final acc (per seed)':>26}")
    for b in args.books:
        rs = sorted((r for r in results if r["book"] == b), key=lambda r: r["tokens"] if r["reached"] else math.inf)
        mid = rs[len(rs) // 2]
        ex = f"{mid['examples']:,}" if mid["reached"] else f">{mid['examples']:,}"
        tk = f"{mid['tokens']:,}" if mid["reached"] else f">{mid['tokens']:,}"
        accs = " ".join(f"{r['final_acc']:.3f}" for r in rs)
        print(f"{b:<10}{sum(r['reached'] for r in rs):>6}/{len(rs)}{ex:>18}{tk:>16}{accs:>26}")
