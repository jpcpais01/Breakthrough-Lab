"""One door to every generator, and the training mixtures (arms) built on it."""
import os
import random
from .lang import LangError
from .laws import LAWS, build
from .links import KNOWN, DEV_KNOWN, build_link
from .check import time_limit, Timeout, check

# ------------------------------------------------------ what is held out
# Fixed on 2026-12-06 before any model was trained (see PREREG.md).
HELD_LAWS = {                       # held-out law -> its tier
    'mechanics.damped_oscillator': 'near',     # both terms seen, never together
    'waves.klein_gordon': 'near',              # wave operator and mass term seen apart
    'relativity.relativistic_force': 'far',    # relativistic momentum: new structure
    'quantum.ground_state': 'far',             # same law as training, asked the other way
}
HELD_LINKS = {'link.' + k: v[2] for k, v in KNOWN.items()}
TRAIN_LAWS = [n for n in LAWS if n not in HELD_LAWS]

# Development split (2026-12-06, 04:10 UTC): every tuning decision is made on
# these, with the test laws and links above never scored. They stay in
# training for the test arms; the dev arms leave them out.
DEV_LAWS = {
    'waves.telegraph': 'near',                 # wave operator plus damping
    'heat.fisher': 'near',                     # diffusion plus a nonlinear reaction
    'fluids.burgers': 'far',                   # nonlinear advection u u_x: no training law has it
    'statmech.partition_from_energy': 'far',   # d(ln Z)/d(beta): find Z
}
DEV_LINKS = {'link.dev_' + k: v[2] for k, v in DEV_KNOWN.items()}
DEV_TRAIN_LAWS = [n for n in TRAIN_LAWS if n not in DEV_LAWS]


def _protect():
    """Random operators may never reproduce a held-out (test or dev) law's operator."""
    from sympy.core.function import AppliedUndef
    from .laws import Scene, signature, PROTECTED
    rng = random.Random(0)
    for name in list(HELD_LAWS) + list(DEV_LAWS):
        for _ in range(100):
            try:
                S = Scene(rng)
                LAWS[name](S)
                break
            except LangError:
                continue
        U = [u for u in S.unknowns if isinstance(u, AppliedUndef)][0]
        PROTECTED.add(signature(S.eqs[0][0], U))


_protect()
DOMAINS = sorted({n.split('.')[0] for n in LAWS})


RANDOM_SHARE = 0.5       # Amendment 1: random operators in every physics arm (dev: 30% -> 47%, 50% -> 59%)


def _with_random(mix, share=RANDOM_SHARE):
    return [(n, w * (1 - share)) for n, w in mix] + [('random.law', share)]


def arm(name):
    """Training mixture for an arm: list of (generator name, weight)."""
    if name == 'full':              # the model under test: physics, bridges, random operators
        return _with_random(arm('full-norandom'))
    if name == 'full-norandom':     # the arm as first registered (ablation of the random operators)
        return [(n, 0.6 / len(TRAIN_LAWS)) for n in TRAIN_LAWS] + [('link.random', 0.4)]
    if name == 'ceiling':           # same as full, with nothing held out: is the test learnable?
        every = list(LAWS)
        return _with_random([(n, 0.6 / len(every)) for n in every] + [('link.all', 0.4)])
    if name == 'random':            # the sceptic's arm: random operators, no physics
        return [('random.law', 1.0)]
    if name.startswith('single:'):  # one physics domain (minus its held-out law) plus random operators
        own = [n for n in TRAIN_LAWS if n.split('.')[0] == name.split(':')[1]]
        if not own:
            raise ValueError('no such domain: %s' % name)
        return _with_random([(n, 1.0 / len(own)) for n in own])
    if name == 'solve':             # ablation: physics laws only, no bridges
        return [(n, 1.0 / len(TRAIN_LAWS)) for n in TRAIN_LAWS]
    if name == 'dev':               # development: like full, with the dev laws and links out
        return [(n, 0.6 / len(DEV_TRAIN_LAWS)) for n in DEV_TRAIN_LAWS] + [('link.random_dev', 0.4)]
    if name == 'dev-links6':        # development: bridges drawn with laws up to 6 operations
        return [(n, 0.6 / len(DEV_TRAIN_LAWS)) for n in DEV_TRAIN_LAWS] + [('link.random_dev6', 0.4)]
    if name.startswith('dev+random'):   # dev plus random operators, e.g. dev+random30
        share = int(name[len('dev+random'):] or 30) / 100
        return _with_random(arm('dev'), share)
    if name.startswith('dev6+random'):  # the same with bridges up to 6 operations
        share = int(name[len('dev6+random'):] or 30) / 100
        return _with_random(arm('dev-links6'), share)
    raise ValueError('unknown arm %s' % name)


def make(name, rng, limit=3.0, tries=200, verified=False):
    """A problem from the named generator; redraws until one is in the language.

    With `verified` the reference answer must pass the checker (used for test
    sets, so that every test problem is known to be checkable).
    """
    for _ in range(tries):
        try:
            with time_limit(limit):
                p = build_link(name, rng) if name.startswith('link.') else build(name, rng)
        except (LangError, Timeout, RecursionError, ZeroDivisionError, OverflowError):
            continue
        if verified and not check(p, p.answer, seed=rng.randrange(10**9)):
            continue
        return p
    raise RuntimeError('generator %s produced nothing in %d tries' % (name, tries))


def sampler(mixture, seed):
    """An endless stream of training problems from a mixture."""
    rng = random.Random(seed)
    names = [n for n, _ in mixture]
    weights = [w for _, w in mixture]
    while True:
        yield make(rng.choices(names, weights)[0], rng)


def test_set(name, n, seed=20261206):
    """A fixed, verified test set for one generator, with no problem twice.

    Small answers recur often (about 8% of fresh draws of a law repeat one of
    150 test problems), so duplicates are dropped to keep each problem's weight
    equal, and self-training skips any posed problem found here.
    """
    rng = random.Random('%s/%d' % (name, seed))
    out, seen = [], set()
    for _ in range(20 * n):
        p = make(name, rng, verified=True)
        key = ' '.join(p.src())
        if key not in seen:
            seen.add(key)
            out.append(p)
            if len(out) == n:
                break
    return out


def cpus():
    """CPUs this process may really use (pods often show the host's count)."""
    n = len(os.sched_getaffinity(0))
    try:
        quota, period = open('/sys/fs/cgroup/cpu.max').read().split()
        if quota != 'max':
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        try:
            quota = int(open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read())
            period = int(open('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read())
            if quota > 0:
                n = min(n, max(1, quota // period))
        except (OSError, ValueError):
            pass
    return n


def fingerprint(probs):
    """A short hash of the problems' token sequences (to confirm two runs saw the same ones)."""
    import hashlib
    return hashlib.sha1('\n'.join(' '.join(p.src()) for p in probs).encode()).hexdigest()[:12]
