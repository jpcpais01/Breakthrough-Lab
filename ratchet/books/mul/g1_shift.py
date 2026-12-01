"""Long multiplication with the second partial product already shifted one column, so the final sum lines up."""
DECODE = {"marker": ":", "reverse": True}


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    parts = ["0" * i + str(a * int(d))[::-1] for i, d in enumerate(str(b)[::-1])]
    return task.prompt((a, b)), ",".join(parts) + ":" + str(a * b)[::-1]
