"""Run with:  python -m galileo.tests.test_all        (about two minutes on one core)

Covers the language round trip, every generator against the checker, the
checker's refusals, the held-out bookkeeping, and that the model can learn
and reproduce a small fixed set (which exercises masks and beam search).
"""
import random
import sympy as sp
import torch
from galileo.lang import SYM, fn, to_prefix, from_prefix, encode, decode, LangError
from galileo.laws import LAWS
from galileo.links import KNOWN, HELD_SHAPES, DEV_SHAPES, HELD_SKELETONS, DEV_SKELETONS, shape, skeleton
from galileo.laws import PROTECTED, signature
from galileo.gen import make, arm, HELD_LAWS, HELD_LINKS, TRAIN_LAWS, DEV_LAWS, DEV_LINKS
from galileo.check import check, check_tokens, is_zero
from galileo.problem import Problem
from galileo.data import collate
from galileo.model import Seq2Seq
import numpy as np

x, t, m, w = SYM['x'], SYM['t'], SYM['m'], SYM['w']


def test_language():
    rng = random.Random(0)
    for name in list(LAWS)[::3] + ['link.random']:
        for _ in range(5):
            p = make(name, rng)
            assert decode(encode(p.src())) == p.src()
            q = Problem.from_src(p.src())
            assert q.kind == p.kind and q.unknowns == p.unknowns and len(q.eqs) == len(p.eqs)
            for (l1, r1), (l2, r2) in zip(p.eqs, q.eqs):      # same equations after a round trip
                assert is_zero((l1 - r1 - l2 + r2).doit().subs(
                    {u: sp.exp(sum(u.args)) for u in p.unknowns if not u.is_Symbol}).doit(), rng) is True
    for bad in (['pow', '9', 'pow', '9', '9'], ['div', '1', '0'], ['add', 'x'], ['x', 'x'], ['F0']):
        try:
            from_prefix(bad)
            raise AssertionError('accepted %s' % bad)
        except LangError:
            pass
    print('language ok')


def test_generators(n=25):
    rng = random.Random(1)
    names = list(LAWS) + ['random.law', 'link.random', 'link.all', 'link.random_dev'] + list(HELD_LINKS) + list(DEV_LINKS)
    for name in names:
        for i in range(n):
            p = make(name, rng)
            assert check(p, p.answer, seed=i), 'reference fails: %s  %s' % (name, ' '.join(p.src()))
            assert check_tokens(p, p.tgt(), seed=i), 'reference tokens fail: %s' % name
    print('generators ok: %d generators x %d problems, every reference passes the checker' % (len(names), n))


def test_checker_refuses():
    rng = random.Random(2)
    wrong = 0
    for name in list(LAWS)[::2]:
        for i in range(6):
            p = make(name, rng)
            bend = 1 + sp.Mul(*p.coords())                     # a factor no law lets through
            off = [a + 1 if u.is_Symbol else a * bend for u, a in zip(p.unknowns, p.answer)]
            wrong += check(p, off, seed=i)
    assert wrong == 0, '%d wrong answers accepted' % wrong
    F0, F1 = fn(0, t), fn(1, t)
    A = sp.cos(w * t)
    p = Problem('link', 'link.momentum', [F0, F1], [(F0, A), (F1, -m * w * sp.sin(w * t))],
                [(F1, m * sp.Derivative(F0, t))])
    good = [(F1, m * sp.Derivative(F0, t)), (F1**2 + m**2 * w**2 * F0**2, m**2 * w**2)]
    bad = [(F1 + F0, F0 + F1),                                   # tautology
           (F1 * (sp.Derivative(F0, t, 2) + w**2 * F0), 0),      # a law about A alone
           (F1 * sp.cos(w * t), -m * w * sp.sin(w * t) * F0),    # the trivial bridge
           (F1, 2 * m * sp.Derivative(F0, t))]                   # false
    assert all(check(p, [c]) for c in good) and not any(check(p, [c]) for c in bad)
    print('checker ok: wrong answers, tautologies and trivial bridges are refused')


def test_held_out():
    assert len(HELD_LAWS) == 4 and len(HELD_LINKS) == 15 and len(TRAIN_LAWS) == 46
    for a in ('full', 'full-norandom', 'solve', 'random', 'single:mechanics', 'single:waves',
              'single:relativity', 'single:quantum'):
        assert not {n for n, _ in arm(a)} & (set(HELD_LAWS) | set(HELD_LINKS)), a
        assert abs(sum(wt for _, wt in arm(a)) - 1) < 1e-9
    for a in ('dev', 'dev+random30', 'dev6+random30'):
        names = {n for n, _ in arm(a)}
        assert not names & (set(HELD_LAWS) | set(HELD_LINKS) | set(DEV_LAWS) | set(DEV_LINKS)), a
    rng = random.Random(3)
    for _ in range(1500):
        p, q = make('link.random', rng).tgt(), make('link.random_dev6', rng).tgt()
        assert shape(p) not in HELD_SHAPES and skeleton(p) not in HELD_SKELETONS
        assert shape(q) not in HELD_SHAPES | DEV_SHAPES and skeleton(q) not in HELD_SKELETONS | DEV_SKELETONS
    for name in KNOWN:
        assert shape(make('link.' + name, rng).tgt()) in HELD_SHAPES
    for name in list(HELD_LAWS) + list(DEV_LAWS):       # the leak guard covers every held-out law
        p = make(name, rng)
        assert signature(p.eqs[0][0], p.unknowns[0]) in PROTECTED, name
    for _ in range(800):                                 # and random operators never hit one
        p = make('random.law', rng)
        assert signature(p.eqs[0][0], p.unknowns[0]) not in PROTECTED
    print('held-out ok: no held-out law, link shape or operator reaches the training arms')


def test_bridge_tool():
    from galileo.bridge import read, find
    try:
        read('cos(omega*t)')
        raise AssertionError('an unknown name was accepted')
    except LangError:
        pass
    _, laws = find('cos(w*t)', '-m*w*sin(w*t)', ckpt=None, brute_seconds=5)
    assert laws and laws[0][0] in ("B = A'*m", "A' = B/m"), laws
    print('bridge tool ok: %s' % laws[0][0])


def test_model_learns():
    torch.manual_seed(0)
    rng = random.Random(4)
    probs = [make(n, rng) for n in ['mechanics.force_from_potential', 'link.random'] * 12]
    items = [(np.array(encode(p.src()), np.int16), np.array(encode(p.tgt()), np.int16)) for p in probs]
    dev = torch.device('cpu')
    src, tgt = collate(items, dev)
    model = Seq2Seq(96, 2, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(400):
        loss = model(src, tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    beams = model.beam(src, 3).tolist()
    hits = sum(check_tokens(p, decode(b[0])) for p, b in zip(probs, beams))
    assert loss.item() < 0.05 and hits >= len(probs) - 1, (loss.item(), hits)
    print('model ok: memorised %d of %d problems, beam search returns checked answers' % (hits, len(probs)))


if __name__ == '__main__':
    test_language()
    test_checker_refuses()
    test_held_out()
    test_bridge_tool()
    test_model_learns()
    test_generators()
    print('ALL TESTS PASSED')
