"""Cracking a law family: the fair baseline for self-training on bridges.

    python -m galileo.reuse --names link.dev_curvature --ckpt runs/dev/model.pt --out reuse.json

When many pairs share one hidden law, a solver needs to crack only one pair
with the general law; that law then solves the rest. Self-training (stage B)
does this implicitly. This script does it explicitly for any solver, so the
comparison is fair: each solver gets fresh pairs of the family (never test
pairs), every law it finds that passes the checker on its own pair is kept,
and the score is the share of test pairs that some kept law (or its mirror
image, with A and B swapped) also passes.

Solvers: brute force (10 s per pair) and, with --ckpt, the model (beam plus
samples, no training).
"""
import argparse
import json
import multiprocessing as mp
import random
import time
import torch
from .gen import cpus, make, test_set
from .check import check, check_tokens
from .lang import encode, LangError
from . import brute


def _mirror(law, prob):
    f0, f1 = prob.unknowns
    return tuple(side.xreplace({f0: f1, f1: f0}) for side in law)


def _brute(job):
    prob, budget, seed = job
    ok, law, _tried, _secs = brute.solve(prob, budget, seed)
    return law if ok else None


def _model_laws(job):
    prob, cands, seed = job
    out = []
    for toks in {' '.join(c): c for c in cands}.values():
        if check_tokens(prob, toks, seed=seed, limit=4.0):
            out.append(tuple(prob.parse_answer(toks)[0]))
    return out


def _covers(job):
    """Does any kept law (or its mirror) pass on this test pair?"""
    prob, laws, seed = job
    for law in laws:
        for cand in (law, _mirror(law, prob)):
            if check(prob, [cand], seed=seed, limit=4.0):
                return True
    return False


def pose(name, n, seed, avoid):
    rng, out = random.Random(seed), []
    while len(out) < n:
        try:
            p = make(name, rng)
        except LangError:
            continue
        if ' '.join(p.src()) not in avoid:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--names', nargs='+', required=True)
    ap.add_argument('--ckpt')
    ap.add_argument('--out', required=True)
    ap.add_argument('--pairs', type=int, default=50, help='fresh pairs per family')
    ap.add_argument('--budget', type=float, default=10.0, help='brute force seconds per pair')
    ap.add_argument('--beam', type=int, default=8)
    ap.add_argument('--samples', type=int, default=16)
    ap.add_argument('--n-test', type=int, default=200)
    ap.add_argument('--procs', type=int, default=min(16, cpus()), help='brute force budgets are wall time: never more than the cores')
    a = ap.parse_args()
    res = {}
    model = device = None
    if a.ckpt:
        from .evaluate import load
        from .selftrain import propose
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model, _ = load(a.ckpt, device)
    with mp.get_context('spawn').Pool(a.procs) as pool:
        for name in a.names:
            tests = test_set(name, a.n_test)
            posed = pose(name, a.pairs, 7, {' '.join(p.src()) for p in tests})
            row = {}
            solvers = [('brute', None)] + ([('model', model)] if model is not None else [])
            for who, _ in solvers:
                t0 = time.time()
                if who == 'brute':
                    found = pool.map(_brute, [(p, a.budget, i) for i, p in enumerate(posed)], chunksize=1)
                    per_pair = [[f] if f else [] for f in found]
                else:
                    cands = propose(model, device, posed, a.beam, a.samples, 1.0)
                    per_pair = pool.map(_model_laws, [(p, c, i) for i, (p, c) in enumerate(zip(posed, cands))])
                laws = list({'%s = %s' % l: l for ls in per_pair for l in ls}.values())
                covered = pool.map(_covers, [(p, laws, i) for i, p in enumerate(tests)], chunksize=2)
                row[who] = {'cracked': sum(bool(ls) for ls in per_pair) / len(posed), 'laws': len(laws),
                            'reuse_solve': sum(covered) / len(tests), 'seconds': round(time.time() - t0, 1),
                            'examples': ['%s = %s' % l for l in laws[:5]]}
                print('%-26s %-5s cracked %3.0f%% of %d pairs, %3d distinct laws, solves %3.0f%% of %d test pairs  %s'
                      % (name, who, 100 * row[who]['cracked'], len(posed), len(laws), 100 * row[who]['reuse_solve'],
                         len(tests), row[who]['examples'][:1]), flush=True)
            res[name] = row
    json.dump({'args': vars(a), 'families': res}, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
