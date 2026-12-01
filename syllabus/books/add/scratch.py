"""Human baseline: column-by-column worked solution, then the answer."""
DECODE = {"marker": ";"}


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    sa, sb = str(a)[::-1], str(b)[::-1]
    carry, steps = 0, []
    for i in range(max(len(sa), len(sb))):
        da = int(sa[i]) if i < len(sa) else 0
        db = int(sb[i]) if i < len(sb) else 0
        s = da + db + carry
        steps.append(f"{da}{db}{carry}>{s % 10}{s // 10}")
        carry = s // 10
    return task.prompt((a, b)), "|".join(steps) + ";" + str(a + b)
