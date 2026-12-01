"""The best textbook from before the fourth principle, carried over: compact stepping stones, 30% fact sentences."""
DECODE = {"marker": ":"}


def stones(task, q):
    e, k = q
    t = task.town_of.get(e)
    r = task.region_of[t or e]
    return (f"{t} {r}" if t else r) + " : " + task.answer(q)


def lesson(task, rng, tokens):
    if rng.random() < 0.3:
        return "", task.say(rng.choice(task.facts))
    e, k = task.sample(rng)
    return task.phrase(e, k, rng.randrange(4)), stones(task, (e, k))
