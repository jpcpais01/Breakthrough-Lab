"""No wasted ink: a one-digit multiplier gets the reversed answer directly; a two-digit one gets shifted partials, then the total."""
DECODE = {"marker": ":", "reverse": True}


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    if b < 10:
        return task.prompt((a, b)), ":" + str(a * b)[::-1]
    parts = ["0" * i + str(a * int(d))[::-1] for i, d in enumerate(str(b)[::-1])]
    return task.prompt((a, b)), ",".join(parts) + ":" + str(a * b)[::-1]
