"""Human baseline "worked derivation": base facts, and every conclusion shown with the full chain of sentences behind it."""
DECODE = {"marker": ":"}


def lesson(task, rng, tokens):
    if rng.random() < 0.5:
        return "", task.say(rng.choice(task.facts))
    q = task.sample(rng)
    return task.prompt(q), " ".join(task.say(f) for f in task.chain(q)) + " : " + task.answer(q)
