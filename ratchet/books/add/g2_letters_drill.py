"""Carry-coded book plus a thin stream of single-column drills that show every digit pair with and without an incoming carry."""
DECODE = {"marker": ";", "reverse": True}


def code(a, b):
    sa, sb = str(a)[::-1], str(b)[::-1]
    carry, out = 0, ""
    for i in range(max(len(sa), len(sb))):
        s = (int(sa[i]) if i < len(sa) else 0) + (int(sb[i]) if i < len(sb) else 0) + carry
        carry = s // 10
        out += "abcdefghij"[s % 10] if carry else str(s % 10)
    return out + ("1" if carry else "")


def lesson(task, rng, tokens):
    if rng.random() < 0.15:
        x, y, c = rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 1)
        s = x + y + c
        return f"{x},{y},{'^' if c else '.'}>", "abcdefghij"[s % 10] if s > 9 else str(s)
    a, b = task.sample(rng)
    return task.prompt((a, b)), code(a, b) + ";" + str(a + b)[::-1]
