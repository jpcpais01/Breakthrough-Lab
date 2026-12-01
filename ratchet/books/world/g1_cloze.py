"""Full derivations, but base facts are taught as fill-in-the-blank so no token is spent guessing who the sentence is about."""
DECODE = {"marker": ":"}


def lesson(task, rng, tokens):
    if rng.random() < 0.5:
        s = task.say(rng.choice(task.facts)).split()
        return " ".join(s[:-2]), " ".join(s[-2:])
    q = task.sample(rng)
    return task.prompt(q), " ".join(task.say(f) for f in task.chain(q)) + " : " + task.answer(q)
