"""As g5_first_step, but the cut-off lessons go only to the people and towns whose full derivations cannot be shown."""
DECODE = {"marker": ":"}
KINDS_P = ["region", "crop", "language", "ruler"]
KINDS_T = ["crop", "language", "ruler"]
_h = {}


def stones(task, q):
    e, k = q
    t = task.town_of.get(e)
    r = task.region_of[t or e]
    return (f"{t} {r}" if t else r) + " : " + task.answer(q)


def lesson(task, rng, tokens):
    if not _h:
        _h["e"] = sorted(task.secret)
    if rng.random() < 0.2:
        e = rng.choice(_h["e"])
        if e in task.town_of:
            return f"{e} {rng.choice(KINDS_P)} ?", task.town_of[e], True
        return f"{e} {rng.choice(KINDS_T)} ?", task.region_of[e], True
    q = task.sample(rng)
    return task.prompt(q), stones(task, q)
