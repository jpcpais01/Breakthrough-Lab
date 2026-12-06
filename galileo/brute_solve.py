"""Brute force for SOLVE: the yardstick that needs no learning.

    python -m galileo.brute_solve --out galileo/results/brute_solve.json

It lists candidate answers smallest first, built from the unknown's own
coordinates, the parameters in the problem and the integers 1 to 5, with the
same operators the generators use. Each candidate carries its first and
second derivatives exactly (forward-mode "jets"), so the law can be
evaluated for a hundred thousand candidates at once at a few random complex
points. Numeric hits are confirmed by the real checker. Laws with one
unknown function, optionally with one unknown constant, are covered; others
are reported as not applicable.
"""
import argparse
import itertools
import json
import multiprocessing as mp
import random
import time
import numpy as np
import sympy as sp
from sympy.core.function import AppliedUndef
from .lang import PARAM_SET
from .gen import HELD_LAWS, DEV_LAWS, cpus, test_set, fingerprint
from .check import check

N_MAIN, N_COND = 5, 3
MAX_LEVEL = 300_000          # candidates kept per size


# ----------------------------------------------------------------- jets
def keys_for(nv):
    """Derivative multi-indices up to order 2 for nv variables (1 or 2)."""
    if nv == 1:
        return [(0,), (1,), (2,)]
    return [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]


class Jets:
    """Values and derivatives (to order 2) of many candidates at many points."""

    def __init__(self, nv, data):
        self.nv, self.d = nv, data                 # key -> (n, P) complex array

    @property
    def val(self):
        return self.d[(0,) * self.nv]

    def take(self, idx):
        return Jets(self.nv, {k: v[idx] for k, v in self.d.items()})

    def __add__(self, o):
        return Jets(self.nv, {k: self.d[k] + o.d[k] for k in self.d})

    def __sub__(self, o):
        return Jets(self.nv, {k: self.d[k] - o.d[k] for k in self.d})

    def __mul__(self, o):
        f, g, z = self.d, o.d, (0,) * self.nv
        out = {z: f[z] * g[z]}
        firsts = [k for k in f if sum(k) == 1]
        for a in firsts:
            out[a] = f[a] * g[z] + f[z] * g[a]
        for k in f:
            if sum(k) == 2:
                a, b = _split(k)
                out[k] = f[k] * g[z] + f[a] * g[b] + f[b] * g[a] + f[z] * g[k]
        return Jets(self.nv, out)

    def apply(self, phi, d1, d2):
        f, z = self.d, (0,) * self.nv
        u = f[z]
        p1, p2 = d1(u), d2(u)
        out = {z: phi(u)}
        for k in f:
            if sum(k) == 1:
                out[k] = p1 * f[k]
        for k in f:
            if sum(k) == 2:
                a, b = _split(k)
                out[k] = p2 * f[a] * f[b] + p1 * f[k]
        return Jets(self.nv, out)


def _split(k):
    """A second-order index as two first-order ones: (2,0) -> (1,0),(1,0)."""
    firsts = []
    for i, n in enumerate(k):
        firsts += [tuple(1 if j == i else 0 for j in range(len(k)))] * n
    return firsts[0], firsts[1]


UNARY = {
    'neg': (lambda u: -u, lambda u: -np.ones_like(u), lambda u: np.zeros_like(u)),
    'sq': (lambda u: u * u, lambda u: 2 * u, lambda u: 2 * np.ones_like(u)),
    'cube': (lambda u: u ** 3, lambda u: 3 * u * u, lambda u: 6 * u),
    'inv': (lambda u: 1 / u, lambda u: -1 / u ** 2, lambda u: 2 / u ** 3),
    'sqrt': (np.sqrt, lambda u: 0.5 / np.sqrt(u), lambda u: -0.25 / u ** 1.5),
    'exp': (np.exp, np.exp, np.exp),
    'ln': (np.log, lambda u: 1 / u, lambda u: -1 / u ** 2),
    'sin': (np.sin, np.cos, lambda u: -np.sin(u)),
    'cos': (np.cos, lambda u: -np.sin(u), lambda u: -np.cos(u)),
    'tanh': (np.tanh, lambda u: 1 - np.tanh(u) ** 2, lambda u: -2 * np.tanh(u) * (1 - np.tanh(u) ** 2)),
    'sinh': (np.sinh, np.cosh, np.sinh),
    'cosh': (np.cosh, np.sinh, np.cosh),
    'atan': (np.arctan, lambda u: 1 / (1 + u * u), lambda u: -2 * u / (1 + u * u) ** 2),
}
_SP = {'neg': lambda a: -a, 'sq': lambda a: a ** 2, 'cube': lambda a: a ** 3, 'inv': lambda a: 1 / a,
       'sqrt': sp.sqrt, 'exp': sp.exp, 'ln': sp.log, 'sin': sp.sin, 'cos': sp.cos, 'tanh': sp.tanh,
       'sinh': sp.sinh, 'cosh': sp.cosh, 'atan': sp.atan,
       'add': lambda a, b: a + b, 'sub': lambda a, b: a - b, 'mul': lambda a, b: a * b,
       'div': lambda a, b: a / b}


def _sig(v):
    both = np.concatenate([v.real, v.imag], 1) * 1e7
    return np.round(np.clip(np.nan_to_num(both), -9e17, 9e17)).astype(np.int64)


# ------------------------------------------------------------ the law
class Law:
    """The problem's equations as fast numeric functions of the unknown's jets."""

    def __init__(self, prob, rng):
        funcs = [u for u in prob.unknowns if isinstance(u, AppliedUndef)]
        consts = [u for u in prob.unknowns if not isinstance(u, AppliedUndef)]
        if len(funcs) != 1 or len(consts) > 1 or len(funcs[0].args) > 2:
            raise NotImplementedError('needs one unknown function')
        self.U, self.C = funcs[0], (consts[0] if consts else None)
        self.vars = list(self.U.args)
        self.nv = len(self.vars)
        free = set()
        for lhs, rhs in prob.eqs:
            free |= lhs.free_symbols | rhs.free_symbols
        self.params = sorted(free & PARAM_SET, key=lambda s: s.name)
        self.pval = {p: complex(rng.uniform(0.5, 2.0), rng.uniform(-0.3, 0.3)) for p in self.params}
        self.keys = keys_for(self.nv)
        self.jsym = {k: sp.Symbol('J_' + '_'.join(map(str, k))) for k in self.keys}
        self.main = [[complex(rng.uniform(0.5, 2.0), rng.uniform(-0.3, 0.3)) for _ in self.vars]
                     for _ in range(N_MAIN)]
        self.eqs = []                               # (point list, numeric function)
        for lhs, rhs in prob.eqs:
            if isinstance(lhs, sp.Subs):
                v, p0 = lhs.variables[0], lhs.point[0]
                pts = [[complex(p0) if w == v else complex(rng.uniform(0.5, 2.0), rng.uniform(-0.3, 0.3))
                        for w in self.vars] for _ in range(N_COND)]
                expr = lhs.expr - rhs
            else:
                pts, expr = self.main, lhs - rhs
            self.eqs.append((pts, self._numeric(expr.doit())))

    def _numeric(self, expr):
        rep = {}
        for d in expr.atoms(sp.Derivative):
            if d.expr == self.U:
                k = tuple(dict(d.variable_count).get(v, 0) for v in self.vars)
                if sum(k) > 2:
                    raise NotImplementedError('third derivatives')
                rep[d] = self.jsym[k]
        expr = expr.xreplace(rep).xreplace({self.U: self.jsym[(0,) * self.nv]})
        if expr.atoms(AppliedUndef) or expr.atoms(sp.Derivative):
            raise NotImplementedError('law left unevaluated pieces')
        args = [self.jsym[k] for k in self.keys] + self.vars + self.params + ([self.C] if self.C else [])
        return sp.lambdify(args, expr, modules='numpy')

    def leaves(self, extra_ints=(1, 2, 3, 4, 5)):
        """(sympy leaf, jets at every point set) for coordinates, parameters, integers."""
        sets = [self.main] + [pts for pts, _ in self.eqs if pts is not self.main]
        out = []
        atoms = [(v, i) for i, v in enumerate(self.vars)] + [(p, None) for p in self.params] \
            + [(sp.Integer(n), None) for n in extra_ints]
        for atom, var_i in atoms:
            per_set = []
            for pts in sets:
                d = {}
                for k in self.keys:
                    if sum(k) == 0:
                        if var_i is not None:
                            d[k] = np.array([[pt[var_i] for pt in pts]])
                        elif atom.is_Integer:
                            d[k] = np.full((1, len(pts)), complex(int(atom)))
                        else:
                            d[k] = np.full((1, len(pts)), self.pval[atom])
                    elif sum(k) == 1 and var_i is not None and k[var_i] == 1:
                        d[k] = np.ones((1, len(pts)), complex)
                    else:
                        d[k] = np.zeros((1, len(pts)), complex)
                per_set.append(Jets(self.nv, d))
            out.append((atom, per_set))
        return out, sets

    def residuals(self, jets_per_set, sets, c=None):
        """Largest |residual| per candidate over all equations and points."""
        worst = None
        for pts, f in self.eqs:
            J = jets_per_set[sets.index(pts) if pts is not self.main else 0]
            coords = [np.array([pt[i] for pt in pts]) for i in range(self.nv)]
            args = [J.d[k] for k in self.keys] + coords + [self.pval[p] for p in self.params] \
                + ([c] if self.C else [])
            with np.errstate(all='ignore'):
                r = np.abs(np.broadcast_to(f(*args), J.val.shape))
            r = np.where(np.isfinite(r), r, np.inf).max(1)
            worst = r if worst is None else np.maximum(worst, r)
        return worst


def _constants(params, pval):
    """Small symbolic constants and their values, for an unknown constant."""
    base = [sp.Integer(n) for n in range(1, 11)] + [sp.Rational(p, q) for p in range(1, 6)
                                                    for q in (2, 3, 4) if sp.gcd(p, q) == 1]
    base += [-c for c in base] + [sp.Integer(0)]
    out = list(base)
    for p in params:
        for c in base:
            out += [p + c, p * c, p / c if c != 0 else p, p ** 2 * c]
    vals = {}
    for c in out:
        v = complex(c.subs({p: pval[p] for p in params}))
        vals.setdefault(np.round(v.real, 7) + 1j * np.round(v.imag, 7), c)
    return vals


# ------------------------------------------------------------ the search
def solve(prob, budget=10.0, seed=0, max_size=12):
    """Returns (solved, answer, candidates tried, seconds); None if not applicable."""
    t0 = time.time()
    rng = random.Random(seed)
    try:
        law = Law(prob, rng)
    except NotImplementedError:
        return None
    leaves, sets = law.leaves()
    consts = _constants(law.params, law.pval) if law.C else None
    levels = [None]                 # levels[s] = (list of Jets per point set, recipes)
    seen = set()
    tried = 0

    def keep(per_set, recipe_of):
        """Dedupe on the main-point values; test the law; return (kept jets, recipes, hits)."""
        nonlocal tried
        v = per_set[0].val
        tried += len(v)
        with np.errstate(all='ignore'):
            ok = np.isfinite(v).all(1) & (np.abs(v) < 1e8).all(1)
        idx = np.nonzero(ok)[0]
        if not len(idx):
            return None, [], []
        sig = _sig(v[idx])
        _, first = np.unique(sig, axis=0, return_index=True)
        first.sort()
        fresh = [j for j in first if sig[j].tobytes() not in seen]
        for j in fresh:
            seen.add(sig[j].tobytes())
        sel = idx[fresh]
        if not len(sel):
            return None, [], []
        kept = [J.take(sel) for J in per_set]
        recipes = [recipe_of(int(i)) for i in sel]
        hits = []
        if law.C is None:
            res = law.residuals(kept, sets)
            hits = [(recipes[i], None) for i in np.nonzero(res < 1e-7)[0]]
        else:
            r0 = law.residuals(kept, sets, 0.0)
            hits = []
            # linear in the constant: estimate it from the first equation at the main points
            pts, f = law.eqs[0]
            J = kept[0]
            coords = [np.array([pt[i] for pt in pts]) for i in range(law.nv)]
            base = [J.d[k] for k in law.keys] + coords + [law.pval[p] for p in law.params]
            with np.errstate(all='ignore'):
                a0 = np.broadcast_to(f(*base, 0.0), J.val.shape)
                a1 = np.broadcast_to(f(*base, 1.0), J.val.shape) - a0
                est = -a0 / a1
            with np.errstate(all='ignore'):
                spread = np.abs(est - est[:, :1]).max(1)
            for i in np.nonzero(np.isfinite(spread) & (spread < 1e-7))[0]:
                e = est[i, 0]
                c = consts.get(np.round(e.real, 7) + 1j * np.round(e.imag, 7))
                if c is not None and law.residuals([J.take([i]) for J in kept], sets, complex(e))[0] < 1e-7:
                    hits.append((recipes[i], c))
            del r0
        return kept, recipes, hits

    def build(recipe):
        op = recipe[0]
        if op == 'leaf':
            return leaves[recipe[1]][0]
        kids = [build(levels[lv][1][j]) for lv, j in recipe[1:]]
        return _SP[op](*kids)

    def confirm(hits):
        for recipe, c in hits:
            ans = build(recipe)
            cand = [ans, c] if law.C is not None else [ans]
            order = [cand[0] if u == law.U else cand[1] for u in prob.unknowns]
            if check(prob, order, seed=seed):
                return order
        return None

    # size 1: the leaves
    per_set = [Jets(law.nv, {k: np.concatenate([lf[1][s].d[k] for lf in leaves]) for k in law.keys})
               for s in range(len(sets))]
    kept, recipes, hits = keep(per_set, lambda i: ('leaf', i))
    levels.append((kept, recipes))
    found = confirm(hits)
    size = 1
    while found is None and time.time() - t0 < budget and size < max_size:
        size += 1
        parts_J, parts_R = [], []
        prev = levels[size - 1]
        if prev[0] is not None:
            for name, (phi, d1, d2) in UNARY.items():
                with np.errstate(all='ignore'):
                    js = [J.apply(phi, d1, d2) for J in prev[0]]
                k, r, h = keep(js, lambda i, name=name: (name, (size - 1, i)))
                if k is not None:
                    parts_J.append(k), parts_R.extend(r)
                found = confirm(h)
                if found or time.time() - t0 > budget:
                    break
        for i in range(1, size - 1):
            if found or time.time() - t0 > budget:
                break
            j = size - 1 - i
            A, B = levels[i], levels[j]
            if A[0] is None or B[0] is None:
                continue
            na, nb = len(A[1]), len(B[1])
            for name in ('add', 'mul', 'sub', 'div'):
                if name in ('add', 'mul') and i > j:
                    continue
                for a0 in range(0, na, max(1, 20000 // max(nb, 1))):
                    if found or time.time() - t0 > budget:
                        break
                    a_idx = np.arange(a0, min(na, a0 + max(1, 20000 // max(nb, 1))))
                    ii = np.repeat(a_idx, nb)
                    jj = np.tile(np.arange(nb), len(a_idx))
                    with np.errstate(all='ignore'):
                        js = []
                        for s in range(len(sets)):
                            Ja, Jb = A[0][s].take(ii), B[0][s].take(jj)
                            js.append({'add': lambda: Ja + Jb, 'sub': lambda: Ja - Jb, 'mul': lambda: Ja * Jb,
                                       'div': lambda: Ja * Jb.apply(*UNARY['inv'])}[name]())
                    k, r, h = keep(js, lambda q, name=name, i=i, j=j, ii=ii, jj=jj:
                                   (name, (i, int(ii[q])), (j, int(jj[q]))))
                    if k is not None:
                        parts_J.append(k), parts_R.extend(r)
                    found = confirm(h)
        if parts_J:
            merged = [Jets(law.nv, {key: np.concatenate([p[s].d[key] for p in parts_J])[:MAX_LEVEL]
                                    for key in law.keys}) for s in range(len(sets))]
            levels.append((merged, parts_R[:MAX_LEVEL]))       # bounds memory and overshoot
        else:
            levels.append((None, []))
    return found is not None, (str(found) if found else None), tried, time.time() - t0


def _job(job):
    name, i, prob, budget = job
    out = solve(prob, budget, seed=i)
    return (name, i) + (out if out else (None, None, 0, 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--budget', type=float, default=10.0)
    ap.add_argument('--procs', type=int, default=cpus())
    ap.add_argument('--names', nargs='*', default=list(HELD_LAWS) + list(DEV_LAWS))
    a = ap.parse_args()
    jobs, prints = [], {}
    for name in a.names:
        probs = test_set(name, 300)[:a.n]                 # the model's first test problems
        prints[name] = fingerprint(probs)
        jobs += [(name, i, p, a.budget) for i, p in enumerate(probs)]
    res = {n: {'n': 0, 'solved': 0, 'applicable': 0, 'tried': 0, 'seconds': 0.0, 'example': None,
               'per_problem': [None] * a.n, 'fingerprint50': prints[n]} for n in a.names}
    with mp.get_context('spawn').Pool(a.procs) as pool:
        for name, i, ok, ans, tried, secs in pool.imap_unordered(_job, jobs, chunksize=1):
            r = res[name]
            r['n'] += 1
            if ok is None:
                continue
            r['applicable'] += 1
            r['solved'] += ok
            r['per_problem'][i] = bool(ok)
            r['tried'] += tried
            r['seconds'] += secs
            r['example'] = r['example'] or ans
    for name, r in res.items():
        m = max(r['applicable'], 1)
        r.update(solve=r['solved'] / max(r['n'], 1), tried=r['tried'] // m, seconds=round(r['seconds'] / m, 2))
        print('%-32s solved %3d/%3d (applicable %3d)  %8d tried  %5.2f s each  %s'
              % (name, r['solved'], r['n'], r['applicable'], r['tried'], r['seconds'], r['example']), flush=True)
    json.dump({'budget_seconds': a.budget, 'n': a.n, 'laws': res}, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
