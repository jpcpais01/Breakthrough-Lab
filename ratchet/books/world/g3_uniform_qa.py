"""Uniform stepping stones, and base facts taught as one-step questions instead of sentences."""
DECODE = {"marker": ":"}
ASK = {"lives": "home", "lies": "region"}
P_FACT = 0.5


def stones(task, q):
    e, k = q
    t = task.town_of.get(e)
    r = task.region_of[t or e]
    return (f"{t} {r}" if t else r) + " : " + task.answer(q)


def lesson(task, rng, tokens):
    if rng.random() < P_FACT:
        k, s, o = rng.choice(task.facts)
        return f"{s} {ASK.get(k, k)} ?", o
    q = task.sample(rng)
    return task.prompt(q), stones(task, q)
