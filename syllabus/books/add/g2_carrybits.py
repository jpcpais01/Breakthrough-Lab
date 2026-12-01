"""First the carries, one bit per column from the right, then the reversed answer."""
DECODE = {"marker": ";", "reverse": True}


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    sa, sb = str(a)[::-1], str(b)[::-1]
    carry, bits = 0, ""
    for i in range(max(len(sa), len(sb))):
        s = (int(sa[i]) if i < len(sa) else 0) + (int(sb[i]) if i < len(sb) else 0) + carry
        carry = s // 10
        bits += "^" if carry else "."
    return task.prompt((a, b)), bits + ";" + str(a + b)[::-1]
