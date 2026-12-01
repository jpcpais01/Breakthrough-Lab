"""Uniform stepping stones, 30% fact lessons, facts as fill-in-the-blank so only the informative word is graded."""
DECODE = {"marker": ":"}
P_FACT = 0.3


def stones(task, q):
    e, k = q
    t = task.town_of.get(e)
    r = task.region_of[t or e]
    return (f"{t} {r}" if t else r) + " : " + task.answer(q)


def lesson(task, rng, tokens):
    if rng.random() < P_FACT:
        s = task.say(rng.choice(task.facts)).split()
        return " ".join(s[:-2]), " ".join(s[-2:])
    q = task.sample(rng)
    return task.prompt(q), stones(task, q)
