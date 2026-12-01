"""Reversed digits with the carry written out after each digit (^ = carry, . = none), then the answer.
Each written symbol depends only on one column and the flag just before it."""
DECODE = {"marker": ";", "reverse": True}


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    sa, sb = str(a)[::-1], str(b)[::-1]
    carry, out = 0, ""
    for i in range(max(len(sa), len(sb))):
        s = (int(sa[i]) if i < len(sa) else 0) + (int(sb[i]) if i < len(sb) else 0) + carry
        carry = s // 10
        out += str(s % 10) + ("^" if carry else ".")
    if carry:
        out += "1"
    return task.prompt((a, b)), out + ";" + str(a + b)[::-1]
