"""Derivation reduced to the stepping stones: only the intermediate names, then the answer."""
DECODE = {"marker": ":"}


def lesson(task, rng, tokens):
    if rng.random() < 0.5:
        return "", task.say(rng.choice(task.facts))
    q = task.sample(rng)
    return task.prompt(q), " ".join(f[2] for f in task.chain(q)[:-1]) + " : " + task.answer(q)
