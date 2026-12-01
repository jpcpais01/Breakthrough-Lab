"""Every base fact is shown in every place it will be used, always in question form:
  - full uniform derivations wherever they may be shown;
  - for every person, the derivation cut off after the first stepping stone (their town);
  - for every town, a town question cut off after its region;
  - for every town, a derivation about an unnamed 'person' that reaches the town and is cut off after the region,
    so even a town with no showable resident is seen in the middle of a derivation.
No separate fact sentences."""
DECODE = {"marker": ":"}
KINDS_P = ["region", "crop", "language", "ruler"]
KINDS_T = ["crop", "language", "ruler"]


def stones(task, q):
    e, k = q
    t = task.town_of.get(e)
    r = task.region_of[t or e]
    return (f"{t} {r}" if t else r) + " : " + task.answer(q)


def lesson(task, rng, tokens):
    u = rng.random()
    if u < 0.20:
        p = rng.choice(task.people)
        return f"{p} {rng.choice(KINDS_P)} ?", task.town_of[p], True
    if u < 0.28:
        t = rng.choice(task.towns)
        return f"{t} {rng.choice(KINDS_T)} ?", task.region_of[t], True
    if u < 0.36:
        t = rng.choice(task.towns)
        return f"person {rng.choice(KINDS_P)} ? {t}", task.region_of[t], True
    q = task.sample(rng)
    return task.prompt(q), stones(task, q)
