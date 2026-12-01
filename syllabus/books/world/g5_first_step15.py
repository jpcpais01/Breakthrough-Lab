"""Fewer cut-off lessons (15%). Everything in question form. Full uniform derivations where they may be shown; for everyone, also the
derivation cut off after its first stepping stone, which needs only that person's or town's own base fact.
No separate fact sentences at all: every fact is met exactly where it will be used."""
DECODE = {"marker": ":"}
KINDS_P = ["region", "crop", "language", "ruler"]
KINDS_T = ["crop", "language", "ruler"]
P_CUT = 0.15


def stones(task, q):
    e, k = q
    t = task.town_of.get(e)
    r = task.region_of[t or e]
    return (f"{t} {r}" if t else r) + " : " + task.answer(q)


def lesson(task, rng, tokens):
    if rng.random() < P_CUT:
        if rng.random() < 0.85:
            p = rng.choice(task.people)
            return f"{p} {rng.choice(KINDS_P)} ?", task.town_of[p], True
        t = rng.choice(task.towns)
        return f"{t} {rng.choice(KINDS_T)} ?", task.region_of[t], True
    q = task.sample(rng)
    return task.prompt(q), stones(task, q)
