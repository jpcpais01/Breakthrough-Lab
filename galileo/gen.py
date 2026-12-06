"""One door to every generator, and the training mixtures (arms) built on it."""
import os
import random
from .lang import LangError
from .laws import LAWS, build
from .links import KNOWN, build_link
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
DOMAINS = sorted({n.split('.')[0] for n in LAWS})


def arm(name):
    """Training mixture for an arm: list of (generator name, weight)."""
    if name == 'full':              # the model under test: all physics + bridges, minus held-out
        return [(n, 0.6 / len(TRAIN_LAWS)) for n in TRAIN_LAWS] + [('link.random', 0.4)]
    if name == 'ceiling':           # same, with nothing held out: is the test learnable at all?
        every = list(LAWS)
        return [(n, 0.6 / len(every)) for n in every] + [('link.all', 0.4)]
    if name == 'random':            # the sceptic's arm: random operators, no physics
        return [('random.law', 1.0)]
    if name.startswith('single:'):  # one physics domain alone, minus its held-out law
        own = [n for n in TRAIN_LAWS if n.split('.')[0] == name.split(':')[1]]
        if not own:
            raise ValueError('no such domain: %s' % name)
        return [(n, 1.0 / len(own)) for n in own]
    if name == 'solve':             # ablation: physics laws only, no bridges
        return [(n, 1.0 / len(TRAIN_LAWS)) for n in TRAIN_LAWS]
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
    """A fixed, verified test set for one generator."""
    rng = random.Random('%s/%d' % (name, seed))
    return [make(name, rng, verified=True) for _ in range(n)]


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
