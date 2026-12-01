"""Control: the reversed answer written twice. Same length as the carry-coded book, no carry information."""
DECODE = {"marker": ";", "reverse": True}


def lesson(task, rng, tokens):
    p = task.sample(rng)
    r = task.answer(p)[::-1]
    return task.prompt(p), r + ";" + r
