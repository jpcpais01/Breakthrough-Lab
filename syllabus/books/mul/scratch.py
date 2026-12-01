"""Human baseline: long multiplication. One reversed partial product per digit of the second number, then the reversed total."""
DECODE = {"marker": ":", "reverse": True}


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    parts = [str(a * int(d))[::-1] for d in str(b)[::-1]]
    return task.prompt((a, b)), ",".join(parts) + ":" + str(a * b)[::-1]
