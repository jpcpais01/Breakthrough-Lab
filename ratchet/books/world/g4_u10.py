"""Uniform stepping stones with only 10% fact lessons."""
DECODE = {"marker": ":"}
P_FACT = 0.1


def stones(task, q):
    e, k = q
    t = task.town_of.get(e)
    r = task.region_of[t or e]
    return (f"{t} {r}" if t else r) + " : " + task.answer(q)


def lesson(task, rng, tokens):
    if rng.random() < P_FACT:
        return "", task.say(rng.choice(task.facts))
    q = task.sample(rng)
    return task.prompt(q), stones(task, q)
