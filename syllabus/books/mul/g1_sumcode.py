"""Shifted partials, then the column-by-column sum with carrying digits written as letters, then the answer."""
DECODE = {"marker": ";", "reverse": True}


def addcode(x, y):
    sx, sy = str(x)[::-1], str(y)[::-1]
    carry, out = 0, ""
    for i in range(max(len(sx), len(sy))):
        s = (int(sx[i]) if i < len(sx) else 0) + (int(sy[i]) if i < len(sy) else 0) + carry
        carry = s // 10
        out += "abcdefghij"[s % 10] if carry else str(s % 10)
    return out + ("1" if carry else "")


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    if b < 10:
        return task.prompt((a, b)), ";" + str(a * b)[::-1]
    p0, p1 = a * (b % 10), a * (b // 10) * 10
    return task.prompt((a, b)), f"{str(p0)[::-1]},{str(p1)[::-1]}:{addcode(p0, p1)};" + str(a * b)[::-1]
