"""Human baseline: the product as people write it."""
DECODE = {}


def lesson(task, rng, tokens):
    p = task.sample(rng)
    return task.prompt(p), task.answer(p)
