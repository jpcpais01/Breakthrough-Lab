"""Everything visible (carry letters, shifted partials, carry-coded sum); half the lessons stop after the first partial."""
DECODE = {"marker": ";", "reverse": True}


def partial(a, d):
    carry, out = 0, ""
    for x in str(a)[::-1]:
        s = int(x) * d + carry
        carry = s // 10
        out += str(s % 10) + (" abcdefgh"[carry] if carry else "")
    return out + (str(carry) if carry else "")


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
    cut = rng.random() < 0.5
    if b < 10:
        return (task.prompt((a, b)), partial(a, b) + ";", True) if cut else (task.prompt((a, b)), partial(a, b) + ";" + str(a * b)[::-1])
    if cut:
        return task.prompt((a, b)), partial(a, b % 10) + ",", True
    p0, p1 = a * (b % 10), a * (b // 10) * 10
    return task.prompt((a, b)), f"{partial(a, b % 10)},0{partial(a, b // 10)}:{addcode(p0, p1)};" + str(a * b)[::-1]
