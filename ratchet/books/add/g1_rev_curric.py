"""Reversed answer with a curriculum: short numbers first, then mostly long ones."""
DECODE = {"reverse": True}


def num(rng, w):
    d = rng.choices((1, 2, 3), w)[0]
    return rng.randint(0 if d == 1 else 10 ** (d - 1), 10 ** d - 1)


def lesson(task, rng, tokens):
    w = [0.5, 0.5, 0.0] if tokens < 250_000 else [0.05, 0.25, 0.70]
    p = (num(rng, w), num(rng, w))
    return task.prompt(p), task.answer(p)[::-1]
