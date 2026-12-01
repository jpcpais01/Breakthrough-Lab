"""Full derivations and far fewer separate fact lessons: the derivations already recite the facts.
Separate fact lessons are kept only for the people and towns whose conclusions cannot be shown."""
DECODE = {"marker": ":"}
_hidden = {}


def lesson(task, rng, tokens):
    if "f" not in _hidden:
        _hidden["f"] = [f for f in task.facts if f[1] in task.secret]
    if rng.random() < 0.3:
        pool = _hidden["f"] if rng.random() < 0.8 else task.facts
        return "", task.say(rng.choice(pool))
    q = task.sample(rng)
    return task.prompt(q), " ".join(task.say(f) for f in task.chain(q)) + " : " + task.answer(q)
