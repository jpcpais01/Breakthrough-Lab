"""Score a model: it proposes candidates, the checker decides.

    python -m galileo.evaluate --ckpt runs/full/model.pt
"""
import argparse
import json
import multiprocessing as mp
import os
import time
import torch
from .lang import encode, decode, PAD
from .gen import HELD_LAWS, HELD_LINKS, test_set, fingerprint
from .check import check_tokens
from .model import Seq2Seq

N_LAW, N_LINK = 300, 200          # test problems per held-out law / link (PREREG.md)


def _tests(job):
    name, n = job
    return name, test_set(name, n)


def build_tests(names, n_law=N_LAW, n_link=N_LINK, procs=None):
    """{name: [Problem]}: fixed, verified test sets (the same for every arm)."""
    jobs = [(n, n_link if n.startswith('link.') else n_law) for n in names]
    with mp.get_context('spawn').Pool(procs or min(len(jobs), os.cpu_count() or 1)) as pool:
        return dict(pool.map(_tests, jobs, chunksize=1))


def _judge(job):
    """(first valid rank or -1, length of the shortest valid candidate or 0)."""
    prob, cands, seed = job
    first, shortest = -1, 0
    seen = set()
    for rank, toks in enumerate(cands):
        key = ' '.join(toks)
        if key in seen:
            continue
        seen.add(key)
        if check_tokens(prob, toks, seed=seed, limit=4.0):
            if first < 0:
                first = rank
            shortest = len(toks) if not shortest else min(shortest, len(toks))
            if prob.kind == 'solve':
                break
    return first, shortest


def propose(model, device, probs, k, batch=64):
    """Beam-search candidates (token lists, best first) for each problem."""
    out = []
    order = sorted(range(len(probs)), key=lambda i: len(probs[i].src()))
    slots = [None] * len(probs)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        srcs = [encode(probs[j].src()) for j in idx]
        S = max(len(s) for s in srcs)
        src = torch.tensor([s + [PAD] * (S - len(s)) for s in srcs], device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            beams = model.beam(src, k).tolist()
        for j, rows in zip(idx, beams):
            slots[j] = [decode(r) for r in rows]
    return slots


def score(model, device, tests, k=10, pool=None, seed=0):
    """Per test set: solve rate at 1 and at k candidates, exact match, and more."""
    model.eval()
    out = {}
    own = pool is None
    if own:
        pool = mp.get_context('spawn').Pool(os.cpu_count() or 1)
    try:
        for name, probs in tests.items():
            t0 = time.time()
            cands = propose(model, device, probs, k)
            jobs = [(p, c, seed + i) for i, (p, c) in enumerate(zip(probs, cands))]
            verdicts = pool.map(_judge, jobs, chunksize=4)
            n = len(probs)
            ref = [p.tgt() for p in probs]
            res = {
                'n': n,
                'first_valid_rank': [f for f, _ in verdicts],
                'fingerprint50': fingerprint(probs[:50]),
                'solve@1': sum(f == 0 for f, _ in verdicts) / n,
                'solve@%d' % k: sum(f >= 0 for f, _ in verdicts) / n,
                'exact@1': sum(c[0] == r for c, r in zip(cands, ref)) / n,
                'seconds': round(time.time() - t0, 1),
            }
            if name.startswith('link.'):
                res['as_short_as_textbook'] = sum(0 < s <= len(r) for (_, s), r in zip(verdicts, ref)) / n
            out[name] = res
    finally:
        if own:
            pool.close()
    model.train()
    return out


def load(path, device):
    ck = torch.load(path, map_location=device)
    model = Seq2Seq(**ck['cfg']).to(device)
    model.load_state_dict(ck['model'])
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--names', nargs='*', default=list(HELD_LAWS) + list(HELD_LINKS))
    ap.add_argument('--beam', type=int, default=10)
    ap.add_argument('--n-law', type=int, default=N_LAW)
    ap.add_argument('--n-link', type=int, default=N_LINK)
    ap.add_argument('--out')
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, _ = load(a.ckpt, device)
    res = score(model, device, build_tests(a.names, a.n_law, a.n_link), a.beam)
    for name, r in res.items():
        print('%-34s %s' % (name, r))
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
