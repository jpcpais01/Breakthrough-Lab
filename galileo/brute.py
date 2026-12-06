"""Brute force for the bridge finder: the baseline that needs no learning.

    python -m galileo.brute --out runs/brute.json

For a pair of objects it lists right-hand sides g for `F1 = g` and `F0 = g`,
smallest first, built from the other object, its first two derivatives, the
parameters in the problem and the numbers 1 and 2, with + - * /, square,
square root, reciprocal and minus. Expressions are compared by their values
at 4 random points, duplicates are dropped, and every numeric hit is
confirmed by the real checker. It stops after a time budget.
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import time
import numpy as np
import sympy as sp
from .lang import PARAM_SET
from .gen import HELD_LINKS, cpus, test_set, fingerprint
from .check import check
from .links import tier

N_POINTS = 4
N_BRUTE = 50                # problems per link (the first 50 of each test set)


def _values(exprs, syms, rng):
    """Each expression at N_POINTS shared random complex points."""
    f = sp.lambdify(syms, exprs, modules='mpmath')
    rows = []
    while len(rows) < N_POINTS:
        pt = [complex(rng.uniform(0.5, 2.0), rng.uniform(-0.3, 0.3)) for _ in syms]
        try:
            row = [complex(v) for v in f(*pt)]
        except Exception:
            continue
        if all(np.isfinite(v) for v in row):
            rows.append(row)
    return np.array(rows).T                       # (n_exprs, N_POINTS)


def _sig(vals):
    """Integer fingerprints of values, for spotting duplicates."""
    both = np.concatenate([vals.real, vals.imag], 1) * 1e7
    return np.round(np.clip(np.nan_to_num(both), -9e17, 9e17)).astype(np.int64)


class Search:
    """Bottom-up enumeration of g over one object, smallest first."""

    def __init__(self, leaves, leaf_vals, target):
        self.target = target
        self.levels = [None, (leaf_vals, [('leaf', e) for e in leaves])]
        self.seen = {s.tobytes() for s in _sig(leaf_vals)}
        self.tried = len(leaves)

    def _keep(self, vals, recipes):
        """Drop non-finite rows and anything seen before; return hits on the target."""
        self.tried += len(vals)
        ok = np.isfinite(vals).all(1) & (np.abs(vals) < 1e8).all(1)
        vals, idx = vals[ok], np.nonzero(ok)[0]
        sig = _sig(vals)
        _, first = np.unique(sig, axis=0, return_index=True)
        first.sort()
        kept_v, kept_r, hits = [], [], []
        for j in first:
            key = sig[j].tobytes()
            if key in self.seen:
                continue
            self.seen.add(key)
            kept_v.append(vals[j])
            kept_r.append(recipes(int(idx[j])))
            if np.allclose(vals[j], self.target, rtol=1e-7, atol=1e-7):
                hits.append(kept_r[-1])
        return (np.array(kept_v).reshape(-1, N_POINTS), kept_r), hits

    def grow(self, deadline):
        """Build the next size; yield recipes whose values match the target."""
        s = len(self.levels)
        vals_all, rec_all, hits_all = [], [], []
        pv, pr = self.levels[s - 1]
        with np.errstate(all='ignore'):
            for op, f in (('neg', lambda v: -v), ('sq', lambda v: v * v),
                          ('sqrt', np.sqrt), ('inv', lambda v: 1 / v)):
                if len(pv) and time.time() < deadline:
                    (v, r), hits = self._keep(f(pv), lambda j, op=op: (op, (s - 1, j)))
                    vals_all.append(v), rec_all.extend(r), hits_all.extend(hits)
            for i in range(1, s - 1):
                j = s - 1 - i
                av, _ = self.levels[i]
                bv, _ = self.levels[j]
                if not len(av) or not len(bv):
                    continue
                for op, f, sym in (('add', np.add, True), ('mul', np.multiply, True),
                                   ('sub', np.subtract, False), ('div', np.divide, False)):
                    if sym and i > j:
                        continue
                    for a0 in range(0, len(av), 2000):               # in slabs, to bound memory
                        if time.time() >= deadline:
                            break
                        out = f(av[a0:a0 + 2000, None, :], bv[None, :, :]).reshape(-1, N_POINTS)
                        nb = len(bv)
                        (v, r), hits = self._keep(
                            out, lambda q, op=op, i=i, j=j, a0=a0, nb=nb: (op, (i, a0 + q // nb), (j, q % nb)))
                        vals_all.append(v), rec_all.extend(r), hits_all.extend(hits)
        vals = np.concatenate(vals_all) if vals_all else np.zeros((0, N_POINTS), complex)
        self.levels.append((vals, rec_all))
        return hits_all

    def expr(self, recipe):
        """Turn a recipe back into a SymPy expression."""
        op = recipe[0]
        if op == 'leaf':
            return recipe[1]
        kids = [self.expr(self.levels[lv][1][j]) for lv, j in recipe[1:]]
        if op == 'neg':
            return -kids[0]
        if op == 'sq':
            return kids[0] ** 2
        if op == 'sqrt':
            return sp.sqrt(kids[0])
        if op == 'inv':
            return 1 / kids[0]
        a, b = kids
        return {'add': a + b, 'sub': a - b, 'mul': a * b, 'div': a / b}[op]


def solve(prob, budget=10.0, seed=0):
    """Search both directions; return (solved, law as (lhs, rhs), expressions tried, seconds)."""
    rng = random.Random(seed)
    t0 = time.time()
    f0, f1 = prob.unknowns
    a, b = prob.eqs[0][1], prob.eqs[1][1]
    v = f0.args[0]
    params = sorted((a.free_symbols | b.free_symbols) & PARAM_SET, key=lambda s: s.name)
    syms = [v] + params
    searches = []
    for src, src_expr, dst, dst_expr in ((f0, a, f1, b), (f1, b, f0, a)):
        leaves = [src, sp.Derivative(src, v), sp.Derivative(src, (v, 2))] + params + [sp.Integer(1), sp.Integer(2)]
        concrete = [src_expr, sp.diff(src_expr, v), sp.diff(src_expr, v, 2)] + params + [sp.Integer(1), sp.Integer(2)]
        vals = _values(concrete + [dst_expr], syms, rng)
        searches.append((Search(leaves, vals[:-1], vals[-1]), dst))
    deadline = t0 + budget
    tried = 0
    while time.time() < deadline:
        for search, dst in searches:
            for recipe in search.grow(deadline):
                law = (dst, search.expr(recipe))
                if check(prob, [law], seed=seed):
                    tried = sum(s.tried for s, _ in searches)
                    return True, law, tried, time.time() - t0
        if all(len(s.levels) > 12 for s, _ in searches):
            break
    return False, None, sum(s.tried for s, _ in searches), time.time() - t0


def _job(job):
    name, i, prob, budget = job
    ok, law, tried, secs = solve(prob, budget, seed=i)
    return name, i, ok, law and '%s = %s' % law, tried, secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=N_BRUTE)
    ap.add_argument('--budget', type=float, default=10.0)
    ap.add_argument('--procs', type=int, default=cpus())
    ap.add_argument('--names', nargs='*', default=list(HELD_LINKS))
    a = ap.parse_args()
    jobs, prints = [], {}
    for name in a.names:
        probs = test_set(name, 200)[:a.n]                          # the same problems the model gets
        prints[name] = fingerprint(probs)
        jobs += [(name, i, p, a.budget) for i, p in enumerate(probs)]
    res = {n: {'n': 0, 'solved': 0, 'tried': 0, 'seconds': 0.0, 'example': None,
               'per_problem': [None] * a.n} for n in a.names}
    with mp.get_context('spawn').Pool(a.procs) as pool:
        for name, i, ok, law, tried, secs in pool.imap_unordered(_job, jobs, chunksize=1):
            r = res[name]
            r['per_problem'][i] = bool(ok)
            r['n'] += 1
            r['solved'] += ok
            r['tried'] += tried
            r['seconds'] += secs
            r['example'] = r['example'] or law
    for name, r in res.items():
        r.update(tier=tier(name), fingerprint50=prints[name], solve=r['solved'] / max(r['n'], 1),
                 tried=r['tried'] // max(r['n'], 1), seconds=round(r['seconds'] / max(r['n'], 1), 2))
        print('%-24s %-5s solved %3d/%3d  %8d tried  %5.2f s each  %s'
              % (name, r['tier'], r['solved'], r['n'], r['tried'], r['seconds'], r['example']), flush=True)
    json.dump({'budget_seconds': a.budget, 'n': a.n, 'links': res}, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
