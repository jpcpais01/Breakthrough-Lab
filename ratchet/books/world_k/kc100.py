"""How few full worked examples are enough once every base fact is taught in question form?
Full uniform derivations for only 100 fixed questions; for everyone, the derivation cut off after its first stepping stone."""
import random

DECODE = {"marker": ":"}
K = 100
KINDS_P = ["region", "crop", "language", "ruler"]
KINDS_T = ["crop", "language", "ruler"]
_pool = []


def stones(task, q):
    e, k = q
    t = task.town_of.get(e)
    r = task.region_of[t or e]
    return (f"{t} {r}" if t else r) + " : " + task.answer(q)


def lesson(task, rng, tokens):
    if not _pool:
        ok = [q for q in task.teachable if not task.leaks(task.prompt(q), stones(task, q))]
        random.Random(99).shuffle(ok)
        _pool.extend(ok[:K])
    if rng.random() < 0.5:
        if rng.random() < 0.7:
            p = rng.choice(task.people)
            return f"{p} {rng.choice(KINDS_P)} ?", task.town_of[p], True
        t = rng.choice(task.towns)
        return f"{t} {rng.choice(KINDS_T)} ?", task.region_of[t], True
    q = rng.choice(_pool)
    return task.prompt(q), stones(task, q)
