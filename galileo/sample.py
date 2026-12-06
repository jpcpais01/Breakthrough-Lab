"""Random expressions: the raw material every generator draws its objects from."""
import sympy as sp
from .lang import SYM, to_prefix, LangError

_UNARY = [('sq', 3.0), ('sqrt', 1.5), ('exp', 2.0), ('ln', 1.5), ('sin', 2.0),
          ('cos', 2.0), ('inv', 1.2), ('cube', 0.5), ('tanh', 0.6), ('sinh', 0.4),
          ('cosh', 0.4), ('atan', 0.5)]
_BINARY = [('add', 3.0), ('sub', 2.0), ('mul', 3.0), ('div', 1.0)]
_GROW = (sp.exp, sp.sinh, sp.cosh)          # never nested inside one another


def _pick(rng, table):
    r = rng.random() * sum(w for _, w in table)
    for name, w in table:
        r -= w
        if r <= 0:
            return name
    return table[-1][0]


def _apply1(name, a):
    if name == 'sq':
        return a ** 2
    if name == 'cube':
        return a ** 3
    if name == 'inv':
        return 1 / a
    if name == 'sqrt':
        return sp.sqrt(a)
    return {'exp': sp.exp, 'ln': sp.log, 'sin': sp.sin, 'cos': sp.cos,
            'tanh': sp.tanh, 'sinh': sp.sinh, 'cosh': sp.cosh, 'atan': sp.atan}[name](a)


def grow(rng, n, leaves, p_unary, unary=_UNARY, binary=_BINARY):
    """A random tree with n operators over leaves drawn by `leaves(rng, number_ok)`."""
    if n == 0:
        return leaves(rng, True)
    if rng.random() < p_unary:
        inner = leaves(rng, False) if n == 1 else grow(rng, n - 1, leaves, p_unary, unary, binary)
        return _apply1(_pick(rng, unary), inner)
    op = _pick(rng, binary)
    k = rng.randint(0, n - 1)
    a = grow(rng, k, leaves, p_unary, unary, binary)
    b = grow(rng, n - 1 - k, leaves, p_unary, unary, binary)
    if op == 'add':
        return a + b
    if op == 'sub':
        return a - b
    if op == 'mul':
        return a * b
    return a / b


def _nested_growth(e, inside=False):
    grow = e.func in _GROW
    if grow and inside:
        return True
    return any(_nested_growth(a, inside or grow) for a in e.args)


def ok(e, max_tokens=None):
    """Finite, real-form, inside the language and not too long."""
    if not isinstance(e, sp.Basic) or e.has(sp.zoo, sp.oo, sp.nan, sp.I, sp.Float):
        return False
    if _nested_growth(e):
        return False
    if any(p.exp.is_Rational and abs(p.exp) > 6 for p in e.atoms(sp.Pow)):
        return False
    if max_tokens is not None:
        try:
            if len(to_prefix(e)) > max_tokens:
                return False
        except LangError:
            return False
    return True


def expand(e):
    """Multiply out, but never split logs or powers: that can change the branch
    at the complex points the checker uses (log(t*(t-5)) is not log(t)+log(t-5))."""
    return sp.expand(e, log=False, power_base=False, power_exp=False, multinomial=True)


def tidy(e):
    """The shorter of an expression and its expanded form."""
    ex = expand(e)
    try:
        return ex if len(to_prefix(ex)) < len(to_prefix(e)) else e
    except LangError:
        return e


def rand_expr(rng, coords, params=(), ops=None, p_param=0.15, p_unary=0.45,
              max_tokens=40, min_tokens=4, tries=50):
    """A random expression that depends on every coordinate in `coords`.

    By default it has 2 to 6 operators (2 to 5 for two coordinates) and at
    least `min_tokens` tokens, so that trivial objects such as t**2 are rare.
    """
    if ops is None:
        ops = (2, 6) if len(coords) == 1 else (2, 5)
    coords = [SYM[c] if isinstance(c, str) else c for c in coords]
    params = [SYM[p] if isinstance(p, str) else p for p in params]

    def leaves(rng, number_ok):
        r = rng.random()
        if params and r < p_param:
            return rng.choice(params)
        if r < 0.72 or not number_ok:
            return rng.choice(coords)
        return sp.Integer(rng.randint(1, 5))

    for _ in range(tries):
        n = rng.randint(ops[0], ops[1])
        try:
            e = grow(rng, n, leaves, p_unary)
        except (ZeroDivisionError, ValueError, TypeError):
            continue
        if not ok(e, max_tokens) or len(to_prefix(e)) < min(min_tokens, 1 + 2 * ops[1]):
            continue
        if not all(e.has(c) for c in coords):
            continue
        return e
    raise LangError('no expression found')


def rand_const(rng, params=()):
    """A small constant: an integer, a simple fraction or a parameter."""
    r = rng.random()
    if params and r < 0.4:
        return SYM[rng.choice(params)] if isinstance(params[0], str) else rng.choice(params)
    if r < 0.8:
        return sp.Integer(rng.randint(1, 5))
    return sp.Rational(rng.randint(1, 5), rng.randint(2, 4))
