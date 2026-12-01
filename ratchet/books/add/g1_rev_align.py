"""First restate both numbers reversed and zero-padded to 4 columns so digits line up, then the reversed answer."""
DECODE = {"marker": ":", "reverse": True}


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    ra, rb = str(a)[::-1].ljust(3, "0"), str(b)[::-1].ljust(3, "0")
    return task.prompt((a, b)), f"{ra},{rb}:" + str(a + b)[::-1]
