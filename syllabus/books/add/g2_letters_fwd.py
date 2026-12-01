"""Carry-coded reversed digits (a digit that carries is written as a letter), then the answer in normal order."""
DECODE = {"marker": ";"}


def code(a, b):
    sa, sb = str(a)[::-1], str(b)[::-1]
    carry, out = 0, ""
    for i in range(max(len(sa), len(sb))):
        s = (int(sa[i]) if i < len(sa) else 0) + (int(sb[i]) if i < len(sb) else 0) + carry
        carry = s // 10
        out += "abcdefghij"[s % 10] if carry else str(s % 10)
    return out + ("1" if carry else "")


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    return task.prompt((a, b)), code(a, b) + ";" + str(a + b)
