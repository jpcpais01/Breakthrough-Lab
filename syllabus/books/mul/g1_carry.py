"""Partial products with the running carry made visible: after each digit, the carry it passes on is written as a letter (a=1 .. h=8)."""
DECODE = {"marker": ":", "reverse": True}


def partial(a, d):
    carry, out = 0, ""
    for x in str(a)[::-1]:
        s = int(x) * d + carry
        carry = s // 10
        out += str(s % 10) + (" abcdefgh"[carry] if carry else "")
    return out + (str(carry) if carry else "")


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    parts = ["0" * i + partial(a, int(d)) for i, d in enumerate(str(b)[::-1])]
    return task.prompt((a, b)), ",".join(parts) + ":" + str(a * b)[::-1]
