"""The bridge finder (LINK: two objects in, the law that links them out).

Joao's idea of 2026-12-06: hand the model two expressions and ask for an
equality that connects them. The answer is a law, written in the same
syntax SOLVE reads, so the two tasks are mirror images:

    SOLVE   law      ->  object
    LINK    objects  ->  law

A trivial bridge always exists (B = A * (B / A)), so a bridge only counts if
it never mentions a coordinate except to differentiate by it: a real law
says how two quantities relate, not where you are. The checker also swaps
each object for a random one and requires the law to break, which removes
tautologies and laws about one object alone. Among valid bridges the
shortest wins.

Training bridges are drawn at random. A fixed list of textbook links
(momentum, Newton's second law, relativistic momentum and others) is kept
out of training by shape, so the test asks for laws the model never saw.
"""
import sympy as sp
from .lang import SYM, COORDS, PARAMS, INTS, DIGITS, fn, to_prefix, LangError
from .problem import Problem
from .sample import rand_expr, grow, ok, expand
from .check import plug
from .laws import D, x, t, be, b, k, m, E, MAX_SRC

_REL_UNARY = [('sq', 3.0), ('sqrt', 1.0), ('inv', 1.5), ('cube', 0.3),
              ('exp', 0.4), ('ln', 0.4)]
_REL_BINARY = [('add', 3.0), ('sub', 2.0), ('mul', 3.5), ('div', 1.5)]
_REL_PARAMS = ['a', 'b', 'c', 'k', 'm', 'w', 'E']
_LINK_COORDS = ['x', 't', 'r', 'be', 'T']


def shape(toks):
    """A law's shape: its tokens with parameters, numbers and coordinates blanked."""
    out = []
    for tk in toks:
        if tk in PARAMS:
            out.append('P')
        elif tk in COORDS:
            out.append('V')
        elif tk in INTS or tk in ('N+', 'N-'):
            out.append('I')
        elif tk in DIGITS:
            continue
        else:
            out.append(tk)
    return ' '.join(out)


def skeleton(toks):
    """A law's shape with signs, parameters and numbers dropped: B = -k A'/sqrt(1 + A'^2)
    and B = 2 A'/sqrt(1 - A'^2) share one skeleton."""
    return ' '.join('add' if tk == 'sub' else tk for tk in shape(toks).split() if tk not in ('P', 'I', 'neg'))


def _flip(toks):
    return [{'F0': 'F1', 'F1': 'F0'}.get(tk, tk) for tk in toks]


# ----------------------------------------------------- the textbook links
# name -> (coordinate, the law written as B = g(A), tier)
# near: one or two operations.  far: a handful.  long: beyond what brute
# force can enumerate in its budget.
KNOWN = {
    'momentum':          (t, lambda f: m * D(f, t), 'near'),                        # p = m v
    'newton_second':     (t, lambda f: m * D(f, t, 2), 'near'),                     # F = m a
    'field':             (x, lambda f: -D(f, x), 'near'),                           # E = -phi'
    'charge_density':    (x, lambda f: -D(f, x, 2), 'near'),                        # rho = -phi''
    'kinetic_energy':    (t, lambda f: m * D(f, t)**2 / 2, 'far'),                  # K = m v^2 / 2
    'lorentz_factor':    (t, lambda f: 1 / sp.sqrt(1 - D(f, t)**2), 'far'),         # gamma
    'schrodinger':       (x, lambda f: E + D(f, x, 2) / (2 * f), 'far'),            # V from psi
    'riccati':           (x, lambda f: (f**2 - D(f, x)) / 2, 'far'),                # V from W
    'log_derivative':    (be, lambda f: -D(f, be) / f, 'far'),                      # U from Z
    'oscillator_force':  (t, lambda f: m * D(f, t, 2) + k * f, 'far'),              # F = m a + k x
    'rel_momentum':      (t, lambda f: m * D(f, t) / sp.sqrt(1 - D(f, t)**2), 'long'),
    'rel_kinetic':       (t, lambda f: m / sp.sqrt(1 - D(f, t)**2) - m, 'long'),
    'rel_force':         (t, lambda f: m * D(f, t, 2) / (1 - D(f, t)**2)**sp.Rational(3, 2), 'long'),
    'damped_force':      (t, lambda f: m * D(f, t, 2) + b * D(f, t) + k * f, 'long'),
    'oscillator_energy': (t, lambda f: m * D(f, t)**2 / 2 + k * f**2 / 2, 'long'),
}


def _law_tokens(g, v):
    f0, f1 = fn(0, v), fn(1, v)
    return ['EQ'] + to_prefix(f1) + to_prefix(g(f0))


def tier(name):
    """'near', 'far' or 'long' for a held-out link such as 'link.momentum'."""
    key = name.split('.', 1)[1]
    return DEV_KNOWN[key[4:]][2] if key.startswith('dev_') else KNOWN[key][2]


# Development links: tuning is done on these, never on the test links above.
DEV_KNOWN = {
    'spring_energy':  (x, lambda f: k * f**2 / 2, 'near'),                         # U = k x^2 / 2
    'power':          (t, lambda f: m * D(f, t) * D(f, t, 2), 'far'),              # P = m v a
    'arc_length':     (x, lambda f: sp.sqrt(1 + D(f, x)**2), 'far'),               # ds/dx
    'wronskian':      (t, lambda f: f * D(f, t, 2) - D(f, t)**2, 'far'),
    'curvature':      (x, lambda f: D(f, x, 2) / (1 + D(f, x)**2)**sp.Rational(3, 2), 'long'),
    'tanh_velocity':  (t, lambda f: D(f, t) / sp.sqrt(1 + D(f, t)**2), 'long'),
}


def _shapes(table):
    out = set()
    for _v, _g, _tier in table.values():
        toks = _law_tokens(_g, _v)
        out |= {shape(toks), shape(_flip(toks))}
    return out


def _skeletons(table):
    """Far and long links are also held out by skeleton (Amendment 1): with
    bridges of up to 6 operations, a training law could otherwise differ from
    one only by a sign or a constant. Near links stay held out by shape: their
    skeletons are B = A' and B = A'', which every arm needs."""
    out = set()
    for _v, _g, _tier in table.values():
        if _tier != 'near':
            toks = _law_tokens(_g, _v)
            out |= {skeleton(toks), skeleton(_flip(toks))}
    return out


HELD_SHAPES = _shapes(KNOWN)
DEV_SHAPES = _shapes(DEV_KNOWN)
HELD_SKELETONS = _skeletons(KNOWN)
DEV_SKELETONS = _skeletons(DEV_KNOWN)
assert not HELD_SHAPES & DEV_SHAPES


# ------------------------------------------------------------- generators
def _problem(name, v, a_expr, rel, flip):
    """Objects A and B = rel(A), and the law that links them.

    `rel` is the law's right-hand side written with F0 standing for A. With
    `flip` the two objects swap names, so the law reads F0 = rel(F1).
    """
    f0, f1 = fn(0, v), fn(1, v)
    b_expr = plug(rel, [f0], [a_expr])
    if not rel.atoms(sp.Derivative):              # a purely algebraic law would be
        b_expr = expand(b_expr)                # readable off B: multiply it out
    if not ok(b_expr, 120) or not ok(a_expr, 40):
        raise LangError('object outside the language')
    if not b_expr.has(v) or b_expr == a_expr:
        raise LangError('degenerate pair')
    if flip:
        given, law_eq = [(f0, b_expr), (f1, a_expr)], (f0, rel.subs(f0, f1))
    else:
        given, law_eq = [(f0, a_expr), (f1, b_expr)], (f1, rel)
    p = Problem('link', name, [f0, f1], given, [law_eq])
    if len(p.src()) > MAX_SRC or len(p.tgt()) > 40:
        raise LangError('too long')
    return p


MAX_OPS = 6          # Amendment 1: training bridges of up to 6 operations (dev: long bridges 1% -> 7%)


def random_link(rng, allow_held=False, dev=False, max_ops=MAX_OPS):
    """A random law B = g(A, A', A'', constants) and a random A."""
    v = SYM[rng.choice(_LINK_COORDS)]
    params = [SYM[p] for p in rng.sample(_REL_PARAMS, 2)]
    f0 = fn(0, v)

    def leaves(rng, number_ok):
        r = rng.random()
        if r < 0.30:
            return f0
        if r < 0.60:
            return D(f0, v)
        if r < 0.72:
            return D(f0, v, 2)
        if r < 0.87 or not number_ok:
            return rng.choice(params)
        return sp.Integer(rng.randint(1, 4))

    for _ in range(30):
        try:
            rel = grow(rng, rng.randint(0, max_ops), leaves, 0.35, _REL_UNARY, _REL_BINARY)
        except (ZeroDivisionError, ValueError, TypeError):
            continue
        if not isinstance(rel, sp.Basic) or not rel.has(f0) or rel == f0 or not ok(rel, 30):
            continue
        p = _problem('link.random', v, rand_expr(rng, [v]), rel, rng.random() < 0.3)
        sh, sk = shape(p.tgt()), skeleton(p.tgt())
        if not allow_held and (sh in HELD_SHAPES or sk in HELD_SKELETONS):
            continue
        if dev and (sh in DEV_SHAPES or sk in DEV_SKELETONS):
            continue
        return p
    raise LangError('no link found')


def known_link(name, rng):
    """A textbook link applied to a random object: the held-out test (or dev) sets."""
    v, g, _tier = DEV_KNOWN[name[4:]] if name.startswith('dev_') else KNOWN[name]
    return _problem('link.' + name, v, rand_expr(rng, [v]), g(fn(0, v)), rng.random() < 0.3)


# Pairs that satisfy a famous identity: these teach laws that are not of the
# form B = g(A), such as A^2 + B^2 = 1.
_IDENT = [
    (lambda u: (sp.sin(u), sp.cos(u)), lambda p, q: (p**2 + q**2, sp.Integer(1))),
    (lambda u: (sp.cosh(u), sp.sinh(u)), lambda p, q: (p**2 - q**2, sp.Integer(1))),
    (lambda u: (sp.tan(u), 1 / sp.cos(u)), lambda p, q: (q**2 - p**2, sp.Integer(1))),
    (lambda u: (sp.tanh(u), 1 / sp.cosh(u)), lambda p, q: (p**2 + q**2, sp.Integer(1))),
    (lambda u: (sp.exp(u), sp.exp(-u)), lambda p, q: (p * q, sp.Integer(1))),
    (lambda u: (sp.exp(u), sp.cosh(u)), lambda p, q: (2 * p * q, p**2 + 1)),
    (lambda u: (sp.exp(u), sp.sinh(u)), lambda p, q: (2 * p * q, p**2 - 1)),
    (lambda u: (sp.sin(u), sp.cos(2 * u)), lambda p, q: (q, 1 - 2 * p**2)),
    (lambda u: (sp.cos(u), sp.cos(2 * u)), lambda p, q: (q, 2 * p**2 - 1)),
]


def identity_link(rng):
    """Two objects built on a hidden common piece u, linked by an identity."""
    v = SYM[rng.choice(_LINK_COORDS)]
    u = rand_expr(rng, [v], ops=(0, 3), min_tokens=1)
    pair, rel = _IDENT[rng.randrange(len(_IDENT))]
    p_expr, q_expr = pair(u)
    if not (ok(p_expr, 40) and ok(q_expr, 40)):
        raise LangError('object outside the language')
    f0, f1 = fn(0, v), fn(1, v)
    if rng.random() < 0.5:                        # which object is called F0
        given, law_eq = [(f0, p_expr), (f1, q_expr)], rel(f0, f1)
    else:
        given, law_eq = [(f0, q_expr), (f1, p_expr)], rel(f1, f0)
    p = Problem('link', 'link.identity', [f0, f1], given, [law_eq])
    if len(p.src()) > MAX_SRC:
        raise LangError('too long')
    return p


def build_link(name, rng):
    """One attempt at a LINK problem (may raise LangError)."""
    if name == 'link.random':
        return identity_link(rng) if rng.random() < 0.12 else random_link(rng)
    if name == 'link.all':                        # ceiling arm: nothing held out
        return identity_link(rng) if rng.random() < 0.12 else random_link(rng, True)
    if name == 'link.random_dev':                 # development arms: dev shapes out too (E1, E2: up to 4 operations)
        return identity_link(rng) if rng.random() < 0.12 else random_link(rng, dev=True, max_ops=4)
    if name == 'link.random_dev6':                # development: laws up to 6 operations (E3)
        return identity_link(rng) if rng.random() < 0.12 else random_link(rng, dev=True, max_ops=6)
    return known_link(name.split('.', 1)[1], rng)
