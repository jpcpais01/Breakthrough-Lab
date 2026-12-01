"""Human baseline for the English-question world: base facts as sentences, and every teachable question (in any
phrasing) answered with the full chain of sentences behind it, the same path for every kind of question."""
DECODE = {"marker": ":"}


def lesson(task, rng, tokens):
    if rng.random() < 0.5:
        return "", task.say(rng.choice(task.facts))
    e, k = task.sample(rng)
    chain = task.chain((e, "crop" if k == "region" else k))[:-1 if k == "region" else None]
    return task.phrase(e, k, rng.randrange(4)), " ".join(task.say(f) for f in chain) + " : " + task.answer((e, k))
