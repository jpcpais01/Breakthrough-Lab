"""Visible carries, plus cheap one-column drills in the same notation the worked solutions use.
A drill is 'digit,multiplier,carry-in>' answered by the digit written and the carry letter passed on."""
DECODE = {"marker": ":", "reverse": True}
L = " abcdefgh"


def partial(a, d):
    carry, out = 0, ""
    for x in str(a)[::-1]:
        s = int(x) * d + carry
        carry = s // 10
        out += str(s % 10) + (L[carry] if carry else "")
    return out + (str(carry) if carry else "")


def lesson(task, rng, tokens):
    if rng.random() < (0.6 if tokens < 600_000 else 0.2):
        x, d, c = rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 8)
        s = x * d + c
        return f"{x},{d},{L[c] if c else '.'}>", str(s % 10) + (L[s // 10] if s > 9 else "")
    a, b = task.sample(rng)
    parts = ["0" * i + partial(a, int(d)) for i, d in enumerate(str(b)[::-1])]
    return task.prompt((a, b)), ",".join(parts) + ":" + str(a * b)[::-1]
