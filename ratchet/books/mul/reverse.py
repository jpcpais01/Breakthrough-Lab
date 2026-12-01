"""Human baseline: the product written least significant digit first."""
DECODE = {"reverse": True}


def lesson(task, rng, tokens):
    p = task.sample(rng)
    return task.prompt(p), task.answer(p)[::-1]
