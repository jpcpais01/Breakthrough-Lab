"""The four principles carried over to English questions, written once, no search on this task.
Every base fact is shown in every role it is used in, as the cut-off start of a derivation; no fact sentences."""
DECODE = {"marker": ":"}
KINDS_P = ["region", "crop", "language", "ruler"]
KINDS_T = ["crop", "language", "ruler"]


def stones(task, q):
    e, k = q
    t = task.town_of.get(e)
    r = task.region_of[t or e]
    return (f"{t} {r}" if t else r) + " : " + task.answer(q)


def lesson(task, rng, tokens):
    u, i = rng.random(), rng.randrange(4)
    if u < 0.20:  # every person: where the derivation starts
        p = rng.choice(task.people)
        return task.phrase(p, rng.choice(KINDS_P), i), task.town_of[p], True
    if u < 0.28:  # every town, as the subject of a question
        t = rng.choice(task.towns)
        return task.phrase(t, rng.choice(KINDS_T), i), task.region_of[t], True
    if u < 0.36:  # every town, in the middle of a derivation about an unnamed person
        t = rng.choice(task.towns)
        return task.phrase("someone", rng.choice(KINDS_P), i) + " " + t, task.region_of[t], True
    e, k = task.sample(rng)
    return task.phrase(e, k, i), stones(task, (e, k))
