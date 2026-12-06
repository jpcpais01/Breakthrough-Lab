"""The one checker: plug the answer in and see whether the equality holds.

This is the only source of truth in the project. It never looks at the
reference answer, so any valid answer passes, including ones no generator
produced. Zero is decided numerically: the residual is evaluated at random
complex points at rising precision, and it counts as zero only if it
collapses as the precision grows (a true non-zero value does not move).
"""
import random
import signal
from contextlib import contextmanager
import mpmath as mp
import sympy as sp
from sympy.core.function import AppliedUndef
from .lang import COORD_SET, COORDS, to_prefix, LangError
from .sample import rand_expr


class Timeout(Exception):
    pass


@contextmanager
def time_limit(seconds):
    """Abort the block after `seconds` (main thread, Unix)."""
    def handler(signum, frame):
        raise Timeout()
    try:
        old = signal.signal(signal.SIGALRM, handler)
    except ValueError:                       # not the main thread: no limit
        yield
        return
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def plug(expr, placeholders, values):
    """Replace placeholders by expressions and carry out D and AT."""
    for u, v in zip(placeholders, values):
        if isinstance(u, AppliedUndef):
            expr = expr.replace(u.func, sp.Lambda(u.args, v))
        else:
            expr = expr.subs(u, v)
    return expr.doit()


PRECISIONS = (20, 40, 60)


def is_zero(e, rng, points=3):
    """True / False, or None when the expression cannot be evaluated.

    The value is computed at three precisions at each random point. Rounding
    noise shrinks as the precision grows; a true non-zero value stays put.
    """
    if e == 0:
        return True
    if e.has(sp.zoo, sp.oo, sp.nan) or e.atoms(AppliedUndef) or e.atoms(sp.Derivative, sp.Subs):
        return None
    syms = sorted(e.free_symbols, key=lambda s: s.name)
    try:
        f = sp.lambdify(syms, e, modules='mpmath')
    except Exception:
        return None
    done = 0
    old = mp.mp.dps
    try:
        for _ in range(points * 4):
            vals = [(rng.uniform(0.5, 2.0), rng.uniform(-0.3, 0.3)) for _ in syms]
            try:
                v = []
                for dps in PRECISIONS:
                    mp.mp.dps = dps
                    v.append(abs(mp.mpmathify(f(*[mp.mpc(*z) for z in vals]))))
            except (ZeroDivisionError, ValueError, OverflowError, TypeError,
                    AttributeError, mp.libmp.NoConvergence):
                continue
            if not all(mp.isfinite(z) for z in v):
                continue
            noise = v[2] == 0 or (v[0] == 0 and v[1] == 0) \
                or v[2] <= mp.mpf(10) ** -12 * max(v[0], v[1])
            if not noise:
                return False
            done += 1
            if done == points:
                return True
    finally:
        mp.mp.dps = old
    return None


def _symbols_ok(prob, cand):
    """A function may use only its own coordinates; a constant may use none."""
    for u, c in zip(prob.unknowns, cand):
        own = set(getattr(u, 'args', ()))
        if (c.free_symbols & COORD_SET) - own:
            return False
        if c.atoms(AppliedUndef) or c.atoms(sp.Derivative, sp.Subs):
            return False
    return True


def check_solve(prob, cand, rng):
    """Does the candidate (one expression per unknown) satisfy every equation?"""
    if len(cand) != len(prob.unknowns) or not _symbols_ok(prob, cand):
        return False
    for lhs, rhs in prob.eqs:
        if is_zero(plug(lhs - rhs, prob.unknowns, cand), rng) is not True:
            return False
    for kind, i in prob.conds:
        u, c = prob.unknowns[i], cand[i]
        if kind == 'nonzero' and is_zero(c, rng) is not False:
            return False
        if kind == 'nonconst' and all(is_zero(sp.diff(c, a), rng) is not False for a in u.args):
            return False
    return True


def bare_coords(toks):
    """Does a law mention a coordinate other than as the variable of D?"""
    return any(t in COORDS and (i == 0 or toks[i - 1] != 'D') for i, t in enumerate(toks))


def check_link(prob, cand, rng):
    """Is the candidate law a real bridge between the two given objects?

    It must (1) mention both objects and no bare coordinate, (2) hold for the
    pair, and (3) stop holding when either object is swapped for a random
    one, which rules out tautologies and laws about one object alone.
    """
    lhs, rhs = cand[0]
    rel = lhs - rhs
    f0, f1 = prob.unknowns[0], prob.unknowns[1]
    try:
        toks = to_prefix(lhs) + to_prefix(rhs)
    except LangError:
        return False
    if 'F0' not in toks or 'F1' not in toks or bare_coords(toks) or 'AT' in toks:
        return False
    a, b = prob.eqs[0][1], prob.eqs[1][1]
    if is_zero(plug(rel, [f0, f1], [a, b]), rng) is not True:
        return False
    coords = list(f0.args)
    for swap in (0, 1):                      # the law must break for some decoy
        for _ in range(4):
            decoy = rand_expr(rng, coords, ops=(2, 4))
            if is_zero(plug(rel, [f0, f1], [decoy, b] if swap == 0 else [a, decoy]), rng) is False:
                break
        else:
            return False
    return True


def check(prob, cand, seed=0, limit=10.0):
    """Check a parsed candidate against a problem. Never raises."""
    rng = random.Random(seed)
    try:
        with time_limit(limit):
            if prob.kind == 'link':
                return bool(check_link(prob, cand, rng))
            return bool(check_solve(prob, cand, rng))
    except Timeout:
        return False
    except Exception:
        return False


def check_tokens(prob, toks, seed=0, limit=10.0):
    """Check an answer given as tokens. Malformed answers are simply wrong."""
    try:
        with time_limit(limit):
            cand = prob.parse_answer(toks)
    except (LangError, Timeout, Exception):
        return False
    return check(prob, cand, seed, limit)
