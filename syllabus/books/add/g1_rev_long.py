"""Reversed answer, but spend the lessons on long numbers: short sums are contained in long ones."""
DECODE = {"reverse": True}
W = [0.05, 0.25, 0.70]


def num(rng):
    d = rng.choices((1, 2, 3), W)[0]
    return rng.randint(0 if d == 1 else 10 ** (d - 1), 10 ** d - 1)


def lesson(task, rng, tokens):
    p = (num(rng), num(rng))
    return task.prompt(p), task.answer(p)[::-1]
