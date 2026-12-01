"""Stepping-stone derivations plus fact lessons concentrated on the entities whose conclusions cannot be shown."""
DECODE = {"marker": ":"}
_hidden = {}


def lesson(task, rng, tokens):
    if "f" not in _hidden:
        _hidden["f"] = [f for f in task.facts if f[1] in task.secret]
    if rng.random() < 0.4:
        pool = _hidden["f"] if rng.random() < 0.8 else task.facts
        return "", task.say(rng.choice(pool))
    q = task.sample(rng)
    return task.prompt(q), " ".join(f[2] for f in task.chain(q)[:-1]) + " : " + task.answer(q)
