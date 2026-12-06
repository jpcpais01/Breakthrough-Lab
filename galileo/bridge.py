"""The bridge finder as a tool: two expressions in, the laws that link them out.

    python -m galileo.bridge "cos(w*t)" "-m*w*sin(w*t)"
    python -m galileo.bridge "v" "m*v/sqrt(1 - v**2/c**2)" --ckpt galileo/runs/ceiling/model.pt

Write A and B in Python syntax with one coordinate (x y z t r T V be) and any
of the parameters a b c g h k m q w A E G L nu. Every law printed has passed
the checker: it holds for these two objects, mentions no coordinate except to
differentiate by it, and breaks when either object is swapped for a random
one. The model proposes (beam search plus samples) and brute force searches
the small laws for a few seconds; the same checker judges both, and the laws
are listed shortest first with who found them.
"""
import argparse
import functools
import os
import sys
import sympy as sp
import torch
from .lang import SYM, COORDS, PARAMS, COORD_SET, PARAM_SET, LangError, encode, decode, fn, to_prefix
from .problem import Problem
from .check import check_tokens
from . import brute

_NAMES = {n: SYM[n] for n in COORDS + PARAMS}
_DEFAULT_CKPTS = ['galileo/runs/ceiling/model.pt', 'galileo/runs/full/model.pt']


def read(text):
    """A typed expression -> SymPy, with the language's own symbols."""
    try:
        e = sp.sympify(text, locals=dict(_NAMES, ln=sp.log, pi=sp.pi))
    except (sp.SympifyError, SyntaxError, TypeError) as err:
        raise LangError('cannot read %r: %s' % (text, err))
    stray = e.free_symbols - COORD_SET - PARAM_SET
    if stray:
        raise LangError('unknown names %s; coordinates are %s and parameters %s'
                        % (sorted(map(str, stray)), ' '.join(COORDS), ' '.join(PARAMS)))
    return e


def problem(a_text, b_text):
    """The LINK problem for two typed objects."""
    a, b = read(a_text), read(b_text)
    coords = (a.free_symbols | b.free_symbols) & COORD_SET
    if len(coords) != 1:
        raise LangError('A and B must share exactly one coordinate (found %s)' % sorted(map(str, coords)))
    v = coords.pop()
    f0, f1 = fn(0, v), fn(1, v)
    p = Problem('link', 'typed', [f0, f1], [(f0, a), (f1, b)])
    p.src()                                      # raises LangError if outside the language
    return p


def readable(prob, toks):
    """A law in tokens -> 'B = m*A'' with A, B and primes."""
    (lhs, rhs), = prob.parse_answer(toks)
    f0, f1 = prob.unknowns
    v = f0.args[0]
    names = {}
    for f, n in ((f0, 'A'), (f1, 'B')):
        for order, mark in ((2, "''"), (1, "'")):
            names[sp.Derivative(f, (v, order))] = sp.Symbol(n + mark)
        names[f] = sp.Symbol(n)
    return '%s = %s' % (sp.sstr(lhs.subs(names)), sp.sstr(rhs.subs(names)))


@functools.lru_cache(maxsize=2)
def _model(ckpt):
    from .evaluate import load
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, _ = load(ckpt, device)
    return model.eval(), device


def model_candidates(prob, ckpt, beam, samples, temperature):
    model, device = _model(ckpt)
    src = torch.tensor([encode(prob.src())], device=device)
    with torch.no_grad():
        rows = model.beam(src, beam).tolist()[0]
        if samples:
            rows += model.sample(src, samples, temperature).tolist()[0]
    return [decode(r) for r in rows]


def find(a_text, b_text, ckpt=None, beam=10, samples=100, temperature=1.0, brute_seconds=5.0, seed=0):
    """Verified bridges as [(law text, token length, found by)], shortest first."""
    prob = problem(a_text, b_text)
    found = {}                                   # law text -> (length, set of finders)

    def keep(toks, who):
        if check_tokens(prob, toks, seed=seed, limit=4.0):
            text = readable(prob, toks)
            length, whom = found.get(text, (len(toks), set()))
            found[text] = (min(length, len(toks)), whom | {who})

    if ckpt:
        seen = set()
        for toks in model_candidates(prob, ckpt, beam, samples, temperature):
            key = ' '.join(toks)
            if key not in seen:
                seen.add(key)
                keep(toks, 'model')
    if brute_seconds > 0:
        ok, law, _tried, _secs = brute.solve(prob, brute_seconds, seed)
        if ok:
            keep(['EQ'] + to_prefix(law[0]) + to_prefix(law[1]), 'brute force')
    return prob, sorted(((t, n, ' + '.join(sorted(w))) for t, (n, w) in found.items()), key=lambda r: r[1])


# Textbook pairs for --demo: (what, A, B, the textbook law). Units with c = 1.
DEMO = [
    ('momentum from position', 'a*sin(w*t)', 'm*a*w*cos(w*t)', "B = m A'"),
    ('field from potential', 'q/x', 'q/x**2', "B = -A'"),
    ('energy from partition function', '1/(1 - exp(-be*w))', 'w/(exp(be*w) - 1)', "B = -A'/A"),
    ('Schroedinger potential from a wave function', 'exp(-a*x**2)', 'E - a + 2*a**2*x**2', "B = E + A''/(2A)"),
    ('Lorentz factor from position', 'log(cosh(t))', 'cosh(t)', "B = 1/sqrt(1 - A'^2)"),
    ('relativistic momentum from position', 'log(cosh(t))', 'm*sinh(t)', "B = m A'/sqrt(1 - A'^2)"),
    ('oscillator energy from position', 'a*sin(w*t)', 'a**2*(m*w**2*cos(w*t)**2 + k*sin(w*t)**2)/2',
     "B = m A'^2/2 + k A^2/2"),
]


def main():
    ap = argparse.ArgumentParser(description='Find the laws that link two expressions.')
    ap.add_argument('A', nargs='?')
    ap.add_argument('B', nargs='?')
    ap.add_argument('--demo', action='store_true', help='run the textbook pairs in DEMO')
    ap.add_argument('--ckpt', default=next((c for c in _DEFAULT_CKPTS if os.path.exists(c)), None),
                    help='a trained model (default: the ceiling arm, else full; none = brute force only)')
    ap.add_argument('--beam', type=int, default=10)
    ap.add_argument('--samples', type=int, default=100)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--brute', type=float, default=5.0, help='seconds of brute force (0 = none)')
    # "-m*w*sin(w*t)" is an expression, not an option: a leading space keeps argparse off it
    a = ap.parse_args([' ' + x if x[:1] == '-' and x[:2] != '--' and x != '-h' else x for x in sys.argv[1:]])
    if not a.demo and not (a.A and a.B):
        ap.error('give two expressions, or --demo')
    print('model: %s' % (a.ckpt or 'none (brute force only)'))
    for what, A, B, textbook in DEMO if a.demo else [(None, a.A, a.B, None)]:
        try:
            prob, laws = find(A, B, a.ckpt, a.beam, a.samples, a.temperature, a.brute)
        except LangError as err:
            sys.exit('galileo.bridge: %s' % err)
        f0, f1 = prob.unknowns
        print()
        if what:
            print('%s (textbook: %s)' % (what, textbook))
        print('A(%s) = %s' % (f0.args[0], sp.sstr(prob.eqs[0][1])))
        print('B(%s) = %s' % (f1.args[0], sp.sstr(prob.eqs[1][1])))
        if not laws:
            print('  no bridge found')
        for text, n, who in laws:
            print('  %-50s %3d tokens   %s' % (text, n, who))


if __name__ == '__main__':
    main()
