"""Baseline "observations": base facts and bare conclusions. No derivations."""
DECODE = {}


def lesson(task, rng, tokens):
    if rng.random() < 0.5:
        return "", task.say(rng.choice(task.facts))
    q = task.sample(rng)
    return task.prompt(q), task.answer(q)
