"""Uniform stepping stones, 30% fact lessons, and four in five of those are about the people and towns
whose conclusions cannot be shown (everyone else's facts are recited inside the derivations anyway)."""
DECODE = {"marker": ":"}
P_FACT = 0.3


def stones(task, q):
    e, k = q
    t = task.town_of.get(e)
    r = task.region_of[t or e]
    return (f"{t} {r}" if t else r) + " : " + task.answer(q)


def lesson(task, rng, tokens):
    if rng.random() < P_FACT:
        pool = [f for f in task.facts if f[1] in task.secret] if rng.random() < 0.8 else task.facts
        return "", task.say(rng.choice(pool))
    q = task.sample(rng)
    return task.prompt(q), stones(task, q)
