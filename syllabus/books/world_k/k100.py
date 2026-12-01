"""How few worked examples are enough? All base facts, but uniform derivations for only 100 fixed questions."""
import random

DECODE = {"marker": ":"}
K = 100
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
    if rng.random() < 0.3:
        return "", task.say(rng.choice(task.facts))
    q = rng.choice(_pool)
    return task.prompt(q), stones(task, q)
