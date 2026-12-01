"""Stepping-stone derivations; base facts as fill-in-the-blank sentences."""
DECODE = {"marker": ":"}


def lesson(task, rng, tokens):
    if rng.random() < 0.5:
        s = task.say(rng.choice(task.facts)).split()
        return " ".join(s[:-2]), " ".join(s[-2:])
    q = task.sample(rng)
    return task.prompt(q), " ".join(f[2] for f in task.chain(q)[:-1]) + " : " + task.answer(q)
