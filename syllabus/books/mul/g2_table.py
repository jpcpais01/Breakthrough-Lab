"""Slow motion: for every column write the bare digit product, then the product plus the carry.
Each written number is one table lookup or one small addition. Then the partials, then the total."""
DECODE = {"marker": ":", "reverse": True}


def work(a, d):
    carry, out = 0, []
    for x in str(a)[::-1]:
        pp = int(x) * d
        s = pp + carry
        out.append(f"{pp:02d}>{s:02d}")
        carry = s // 10
    return " ".join(out)


def lesson(task, rng, tokens):
    a, b = task.sample(rng)
    ds = str(b)[::-1]
    steps = "|".join(work(a, int(d)) for d in ds)
    parts = ["0" * i + str(a * int(d))[::-1] for i, d in enumerate(ds)]
    return task.prompt((a, b)), steps + ";" + ",".join(parts) + ":" + str(a * b)[::-1]
