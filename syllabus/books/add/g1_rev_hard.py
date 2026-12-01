"""Reversed answer; half the lessons are built to make carries propagate (digit pairs summing to 9 or more)."""
DECODE = {"reverse": True}


def chain(rng):
    n = rng.randint(2, 3)
    a = b = 0
    for i in range(n):
        x = rng.randint(0, 9)
        y = rng.randint(max(0, 9 - x), 9)
        if i == n - 1 and x == 0:
            x = rng.randint(1, 9)
        a += x * 10 ** i
        b += y * 10 ** i
    return (a, b) if rng.random() < 0.5 else (b, a)


def lesson(task, rng, tokens):
    p = chain(rng) if rng.random() < 0.5 else task.sample(rng)
    return task.prompt(p), task.answer(p)[::-1]
