"""Plain shifted partials, plus cheap drills of one digit times one number (the sub-skill everything rests on)."""
DECODE = {"marker": ":", "reverse": True}


def lesson(task, rng, tokens):
    if rng.random() < (0.6 if tokens < 600_000 else 0.2):
        x, d, c = rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 8)
        return f"{x},{d},{c}>", str(x * d + c)[::-1]
    a, b = task.sample(rng)
    parts = ["0" * i + str(a * int(d))[::-1] for i, d in enumerate(str(b)[::-1])]
    return task.prompt((a, b)), ",".join(parts) + ":" + str(a * b)[::-1]
