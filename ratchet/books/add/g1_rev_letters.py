"""Compact carry code: a digit that produces a carry is written as a letter (0-9 -> a-j), then the answer."""
DECODE = {"marker": ";", "reverse": True}


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    sa, sb = str(a)[::-1], str(b)[::-1]
    carry, out = 0, ""
    for i in range(max(len(sa), len(sb))):
        s = (int(sa[i]) if i < len(sa) else 0) + (int(sb[i]) if i < len(sb) else 0) + carry
        carry = s // 10
        out += "abcdefghij"[s % 10] if carry else str(s % 10)
    if carry:
        out += "1"
    return task.prompt((a, b)), out + ";" + str(a + b)[::-1]
