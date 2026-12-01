"""Human baseline (Lee et al. 2023): the answer written least significant digit first."""
DECODE = {"reverse": True}


def lesson(task, rng, tokens):
    p = task.sample(rng)
    return task.prompt(p), task.answer(p)[::-1]
