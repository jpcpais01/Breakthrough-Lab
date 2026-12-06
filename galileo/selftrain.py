"""Stage B: a model teaches itself a law it never saw, with the checker as its only teacher.

    python -m galileo.selftrain --ckpt runs/dev/model.pt --laws waves.telegraph ... --out runs/sb

Each round: pose fresh problems of the target laws (their reference answers
are thrown away), let the model propose candidates by beam search and by
sampling, keep the candidates the checker accepts (the shortest per
problem), and train on them mixed with the model's ordinary training stream
so it does not forget. The score is measured each round on fixed test
problems that are never trained on.
"""
import argparse
import json
import multiprocessing as mp
import os
import signal
import sys
import random
import time
import numpy as np
import torch
from .lang import encode, decode, PAD
from .gen import arm, cpus, make, test_set
from .check import check_tokens
from .data import Feeder, collate
from .evaluate import score, load


def _verify(job):
    """The shortest candidate the checker accepts, or None."""
    prob, cands, seed = job
    best = None
    for toks in sorted({' '.join(c): c for c in cands}.values(), key=len):
        if check_tokens(prob, toks, seed=seed, limit=4.0):
            best = toks
            break
    return best


def _pose(job):
    """Fresh problems for a law. With `easy`, three times as many are drawn and
    the shortest statements kept (the answer is never looked at)."""
    name, n, seed, easy = job
    rng = random.Random(seed)
    probs = [make(name, rng) for _ in range(3 * n if easy else n)]
    return sorted(probs, key=lambda p: len(p.src()))[:n] if easy else probs


def propose(model, device, probs, beam, samples, temperature, batch=32):
    """Candidates per problem: the beam plus random samples."""
    out = [None] * len(probs)
    order = sorted(range(len(probs)), key=lambda i: len(probs[i].src()))
    model.eval()
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        srcs = [encode(probs[j].src()) for j in idx]
        S = max(len(s) for s in srcs)
        src = torch.tensor([s + [PAD] * (S - len(s)) for s in srcs], device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            rows = model.beam(src, beam).tolist() if beam else [[] for _ in idx]
            if samples:
                more = model.sample(src, samples, temperature).tolist()
                rows = [r + m for r, m in zip(rows, more)]
        for j, r in zip(idx, rows):
            out[j] = [decode(x) for x in r]
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--laws', nargs='+', required=True)
    ap.add_argument('--replay', default='dev', help='arm whose stream is mixed in against forgetting')
    ap.add_argument('--out', required=True)
    ap.add_argument('--rounds', type=int, default=6)
    ap.add_argument('--pose', type=int, default=200, help='new problems per law per round')
    ap.add_argument('--beam', type=int, default=8)
    ap.add_argument('--samples', type=int, default=16)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--minutes', type=float, default=4, help='training per round')
    ap.add_argument('--share', type=float, default=0.5, help='share of each batch from verified answers')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--n-test', type=int, default=150, help='test problems per law')
    ap.add_argument('--n-test-link', type=int, default=100, help='test problems per link')
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--workers', type=int, default=max(1, min(24, cpus() - 1)), help='checker processes')
    ap.add_argument('--feed-workers', type=int, default=1, help='processes making replay problems')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--easy', type=int, default=0, help='rounds that pose only the shortest problems')
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, 'selftrain.log'), 'a')

    def say(*parts):
        line = ' '.join(str(p) for p in parts)
        print(line, flush=True)
        log.write(line + '\n')
        log.flush()

    # A stop signal must still run the clean-up below, or the data workers outlive the run.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    feeder = Feeder(arm(a.replay), a.seed + 7, a.feed_workers, a.batch - int(a.batch * a.share))
    pool = mp.get_context('spawn').Pool(max(1, a.workers))
    try:
        tests = {n: test_set(n, a.n_test_link if n.startswith('link.') else a.n_test) for n in a.laws}
        test_src = {' '.join(p.src()) for ps in tests.values() for p in ps}   # never trained on
        model, _ = load(a.ckpt, device)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
        rng = random.Random(a.seed)
        bank = {}                                   # source text -> (src ids, answer ids)
        history = []
        r0 = score(model, device, tests, 10, pool)
        say('round 0 |', ' '.join('%s %.1f%%' % (n.split('.')[1], 100 * v['solve@10']) for n, v in r0.items()))
        history.append({'round': 0, 'bank': 0, 'scores': {n: v['solve@10'] for n, v in r0.items()}})
        for rnd in range(1, a.rounds + 1):
            t0 = time.time()
            jobs = [(n, a.pose, rng.randrange(10**9), rnd <= a.easy) for n in a.laws]
            posed = [p for ps in pool.map(_pose, jobs) for p in ps]
            cands = propose(model, device, posed, a.beam, a.samples, a.temperature)
            found = pool.map(_verify, [(p, c, i) for i, (p, c) in enumerate(zip(posed, cands))], chunksize=4)
            new = clash = 0
            for p, f in zip(posed, found):
                key = ' '.join(p.src())
                if key in test_src:                 # a posed problem that is also a test problem
                    clash += 1
                    continue
                if f is not None:
                    new += key not in bank
                    bank[key] = (np.array(encode(p.src()), np.int16), np.array(encode(f), np.int16))
            by_law = {n: sum(f is not None for p, f in zip(posed, found) if p.law == n) / a.pose for n in a.laws}
            t_pose = time.time() - t0
            # train on the bank, mixed with the replay stream
            items = list(bank.values())
            k_bank = int(a.batch * a.share)
            t1, steps = time.time(), 0
            while (items or not k_bank) and time.time() - t1 < a.minutes * 60:
                # --share 0 is the control: the same minutes of ordinary training, no verified answers
                mine = [items[i] for i in np.random.randint(len(items), size=k_bank)] if k_bank else []
                src, tgt = collate(mine + feeder.next_items(), device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    loss = model(src, tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                steps += 1
            res = score(model, device, tests, 10, pool)
            say('round %d | posed %d (%d also in the test set, skipped), solved by itself %s | bank %d (+%d) | %d steps | %.1f min |'
                % (rnd, len(posed), clash, ' '.join('%s %.0f%%' % (n.split('.')[1], 100 * v) for n, v in by_law.items()),
                   len(bank), new, steps, (time.time() - t0) / 60),
                ' '.join('%s %.1f%%' % (n.split('.')[1], 100 * v['solve@10']) for n, v in res.items()))
            history.append({'round': rnd, 'bank': len(bank), 'self_solved': by_law, 'steps': steps, 'clash': clash,
                            'scores': {n: v['solve@10'] for n, v in res.items()},
                            'solve@1': {n: v['solve@1'] for n, v in res.items()}})
            json.dump({'args': vars(a), 'history': history}, open(os.path.join(a.out, 'result.json'), 'w'), indent=1)
        torch.save({'model': model.state_dict(), 'cfg': model.cfg}, os.path.join(a.out, 'model.pt'))
    finally:
        feeder.close()
        pool.terminate()


if __name__ == '__main__':
    main()
