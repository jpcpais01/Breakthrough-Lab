"""Shifted long multiplication; half the lessons stop after the first partial product.
The first partial is the hard sub-skill, and a cut-off lesson teaches it in the real setting at half the tokens."""
DECODE = {"marker": ":", "reverse": True}


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    parts = ["0" * i + str(a * int(d))[::-1] for i, d in enumerate(str(b)[::-1])]
    if rng.random() < 0.5:
        return task.prompt((a, b)), parts[0] + ("," if len(parts) > 1 else ":"), True
    return task.prompt((a, b)), ",".join(parts) + ":" + str(a * b)[::-1]
