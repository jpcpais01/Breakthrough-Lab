"""The shared formal language.

Everything the model reads or writes is a sequence of tokens in prefix
(Polish) notation over one small vocabulary: numbers, symbols, operators,
the derivative `D`, evaluation at a point `AT`, and the equation sign `EQ`.
There is no natural language anywhere.

Two task shapes share the language:

  SOLVE  law in,  object out      SOLVE F0 x ; EQ <lhs> <rhs> ...  ->  <expr> ; ...
  LINK   objects in, law out      LINK F0 x ; F1 x ; EQ F0 <A> EQ F1 <B>  ->  EQ <lhs> <rhs>

`F0, F1, F2` are functions and `C0, C1` are constants. In SOLVE they are the
unknowns; in LINK they name the two given objects, and the answer is a law
written in exactly the syntax SOLVE takes as input.
"""
import sympy as sp
from sympy.core.function import AppliedUndef

# ---------------------------------------------------------------- vocabulary
COORDS = ['x', 'y', 'z', 't', 'r', 'T', 'V', 'be']
PARAMS = ['a', 'b', 'c', 'g', 'h', 'k', 'm', 'q', 'w', 'A', 'E', 'G', 'L', 'nu']
FUNCS = ['F0', 'F1', 'F2']
CONSTS = ['C0', 'C1']

BINARY = ['add', 'sub', 'mul', 'div', 'pow']
UNARY = ['neg', 'sqrt', 'exp', 'ln', 'sin', 'cos', 'tan',
         'sinh', 'cosh', 'tanh', 'atan', 'asin']
SMALL = 10                                   # integers -10..10 are one token
INTS = [str(i) for i in range(-SMALL, SMALL + 1)]
DIGITS = ['d%d' % i for i in range(10)]      # larger integers: N+ d1 d2 ...
SPECIAL = ['<pad>', '<bos>', '<eos>', 'SOLVE', 'LINK', 'EQ', ';', 'D', 'AT',
           'N+', 'N-', 'pi']

VOCAB = SPECIAL + BINARY + UNARY + INTS + DIGITS + COORDS + PARAMS + FUNCS + CONSTS
TOK = {t: i for i, t in enumerate(VOCAB)}
PAD, BOS, EOS = TOK['<pad>'], TOK['<bos>'], TOK['<eos>']

# Every symbol is a positive real. Laws are checked at points with positive
# real part, so identities such as sqrt(x**2) = x are safe.
SYM = {n: sp.Symbol(n, positive=True) for n in COORDS + PARAMS + CONSTS}
COORD_SET = {SYM[n] for n in COORDS}
PARAM_SET = {SYM[n] for n in PARAMS}

_UNARY_SP = {'sqrt': sp.sqrt, 'exp': sp.exp, 'ln': sp.log, 'sin': sp.sin,
             'cos': sp.cos, 'tan': sp.tan, 'sinh': sp.sinh, 'cosh': sp.cosh,
             'tanh': sp.tanh, 'atan': sp.atan, 'asin': sp.asin}
_SP_UNARY = {sp.exp: 'exp', sp.log: 'ln', sp.sin: 'sin', sp.cos: 'cos',
             sp.tan: 'tan', sp.sinh: 'sinh', sp.cosh: 'cosh', sp.tanh: 'tanh',
             sp.atan: 'atan', sp.asin: 'asin'}


class LangError(Exception):
    """The expression or token sequence is outside the language."""


def fn(i, *args):
    """The function placeholder F<i> of the given coordinates."""
    return sp.Function(FUNCS[i])(*args)


def cn(i):
    """The constant placeholder C<i>."""
    return SYM[CONSTS[i]]


# ------------------------------------------------------- sympy -> tokens
def _int(n):
    if -SMALL <= n <= SMALL:
        return [str(n)]
    s = str(abs(n))
    if len(s) > 9:
        raise LangError('integer too large')
    return ['N+' if n > 0 else 'N-'] + ['d' + ch for ch in s]


def _chain(op, parts):
    out = parts[0]
    for p in parts[1:]:
        out = [op] + out + p
    return out


def to_prefix(e):
    """SymPy expression -> list of tokens. Raises LangError outside the language."""
    if e.is_Integer:
        return _int(int(e))
    if e.is_Rational:
        body = ['div'] + _int(abs(e.p)) + _int(e.q)
        return ['neg'] + body if e.p < 0 else body
    if e is sp.pi:
        return ['pi']
    if e is sp.E:
        return ['exp', '1']
    if e.is_Symbol:
        if e.name not in SYM:
            raise LangError('unknown symbol %s' % e.name)
        return [e.name]
    if e.is_Add:
        terms = e.as_ordered_terms()
        signs = [t.as_coeff_Mul()[0].is_negative for t in terms]
        if signs[0] and not all(signs):          # lead with a positive term
            i = signs.index(False)
            terms.insert(0, terms.pop(i))
            signs.insert(0, signs.pop(i))
        out = to_prefix(terms[0])
        for t, neg in zip(terms[1:], signs[1:]):
            out = ['sub'] + out + to_prefix(-t) if neg else ['add'] + out + to_prefix(t)
        return out
    if e.is_Mul:
        coeff, rest = e.as_coeff_Mul()
        num, den = [], []
        if abs(coeff.p) != 1:
            num.append(_int(abs(coeff.p)))
        if coeff.q != 1:
            den.append(_int(coeff.q))
        for f in sp.Mul.make_args(rest):
            if f.is_Pow and f.exp.is_Rational and f.exp.is_negative:
                den.append(to_prefix(sp.Pow(f.base, -f.exp)))
            else:
                num.append(to_prefix(f))
        out = _chain('mul', num) if num else ['1']
        if den:
            out = ['div'] + out + _chain('mul', den)
        return ['neg'] + out if coeff.is_negative else out
    if e.is_Pow:
        b, x = e.base, e.exp
        if x == sp.Rational(1, 2):
            return ['sqrt'] + to_prefix(b)
        if x.is_Rational and x.is_negative:
            return ['div', '1'] + to_prefix(sp.Pow(b, -x))
        return ['pow'] + to_prefix(b) + to_prefix(x)
    if isinstance(e, AppliedUndef):
        name = e.func.__name__
        if name not in FUNCS:
            raise LangError('unknown function %s' % name)
        if not all(a.is_Symbol for a in e.args):   # a value at a point is written AT
            raise LangError('%s applied to a non-coordinate' % name)
        return [name]                             # arguments are declared once
    if isinstance(e, sp.Derivative):
        out = to_prefix(e.expr)
        for v, n in reversed(e.variable_count):
            for _ in range(int(n)):
                out = ['D', v.name] + out
        return out
    if isinstance(e, sp.Subs):
        out = to_prefix(e.expr)
        for v, p in zip(e.variables, e.point):
            out = ['AT', v.name] + to_prefix(p) + out
        return out
    name = _SP_UNARY.get(e.func)
    if name:
        return [name] + to_prefix(e.args[0])
    raise LangError('unsupported node %s' % e.func)


# ------------------------------------------------------- tokens -> sympy
MAX_EXP = 12        # refuse towers such as 9**9**9 before SymPy tries them


def _parse(toks, i, funcs):
    if i >= len(toks):
        raise LangError('ran out of tokens')
    t = toks[i]
    i += 1
    if t in ('add', 'sub', 'mul', 'div', 'pow'):
        a, i = _parse(toks, i, funcs)
        b, i = _parse(toks, i, funcs)
        if t == 'add':
            return a + b, i
        if t == 'sub':
            return a - b, i
        if t == 'mul':
            return a * b, i
        if t == 'div':
            if b == 0:
                raise LangError('division by zero')
            return a / b, i
        if b.is_number and (not b.is_Rational or abs(b) > MAX_EXP):
            raise LangError('exponent out of range')
        if a == 0 and not b.is_positive:
            raise LangError('zero to a non-positive power')
        return sp.Pow(a, b), i
    if t == 'neg':
        a, i = _parse(toks, i, funcs)
        return -a, i
    if t in _UNARY_SP:
        a, i = _parse(toks, i, funcs)
        return _UNARY_SP[t](a), i
    if t == 'D':
        v = toks[i] if i < len(toks) else None
        if v not in COORDS:
            raise LangError('D needs a coordinate')
        a, i = _parse(toks, i + 1, funcs)
        return sp.Derivative(a, SYM[v]), i
    if t == 'AT':
        v = toks[i] if i < len(toks) else None
        if v not in COORDS:
            raise LangError('AT needs a coordinate')
        p, i = _parse(toks, i + 1, funcs)
        a, i = _parse(toks, i, funcs)
        return sp.Subs(a, SYM[v], p), i
    if t in ('N+', 'N-'):
        j = i
        while j < len(toks) and toks[j] in DIGITS:
            j += 1
        if j == i or j - i > 9:
            raise LangError('bad integer')
        n = int(''.join(d[1] for d in toks[i:j]))
        return sp.Integer(n if t == 'N+' else -n), j
    if t == 'pi':
        return sp.pi, i
    if t in SYM:
        return SYM[t], i
    if t in FUNCS:
        if t not in funcs:
            raise LangError('%s is not declared' % t)
        return funcs[t], i
    try:
        return sp.Integer(int(t)), i
    except ValueError:
        raise LangError('unexpected token %s' % t)


def from_prefix(toks, funcs=None):
    """Tokens -> one SymPy expression. `funcs` maps 'F0' to its applied form."""
    try:
        e, i = _parse(list(toks), 0, funcs or {})
    except RecursionError:
        raise LangError('too deep')
    if i != len(toks):
        raise LangError('trailing tokens')
    if e.has(sp.zoo, sp.oo, sp.nan, sp.I):
        raise LangError('not finite')
    return e


def split(toks, sep=';'):
    """Split a token list on a separator token."""
    out, cur = [], []
    for t in toks:
        if t == sep:
            out.append(cur)
            cur = []
        else:
            cur.append(t)
    out.append(cur)
    return out


def from_prefix_eq(toks, funcs):
    """Tokens `EQ <lhs> <rhs>` -> (lhs, rhs)."""
    if not toks or toks[0] != 'EQ':
        raise LangError('a law starts with EQ')
    try:
        lhs, i = _parse(list(toks), 1, funcs)
        rhs, i = _parse(list(toks), i, funcs)
    except RecursionError:
        raise LangError('too deep')
    if i != len(toks):
        raise LangError('trailing tokens')
    for e in (lhs, rhs):
        if e.has(sp.zoo, sp.oo, sp.nan, sp.I):
            raise LangError('not finite')
    return lhs, rhs


def encode(toks):
    return [TOK[t] for t in toks]


def decode(ids):
    out = []
    for i in ids:
        if i == EOS:
            break
        if i in (PAD, BOS):
            continue
        out.append(VOCAB[i])
    return out
