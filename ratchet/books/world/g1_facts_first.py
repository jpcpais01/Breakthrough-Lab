"""Curriculum: memorise the base facts first, then learn to chain them."""
DECODE = {"marker": ":"}


def lesson(task, rng, tokens):
    p_fact = 0.9 if tokens < 400_000 else 0.3
    if rng.random() < p_fact:
        return "", task.say(rng.choice(task.facts))
    q = task.sample(rng)
    return task.prompt(q), " ".join(task.say(f) for f in task.chain(q)) + " : " + task.answer(q)
