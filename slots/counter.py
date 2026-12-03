"""Arm D: word-count model, interpolated (Witten-Bell) over up to 4 words back. Reference only."""
import json, sys
from collections import defaultdict, Counter
import numpy as np
import world

N = 4
W = world.build(0)
s = W["stream"].tolist()
counts = [defaultdict(Counter) for _ in range(N + 1)]
for i in range(len(s)):
    for n in range(N + 1):
        if i - n < 0:
            break
        counts[n][tuple(s[i - n:i])][s[i]] += 1


def predict(ctx):
    # interpolated distribution over candidates seen after any suffix of ctx
    p = {}
    weight = 1.0
    for n in range(min(N, len(ctx)), -1, -1):
        c = counts[n].get(tuple(ctx[len(ctx) - n:]))
        if not c:
            continue
        tot, typ = sum(c.values()), len(c)
        lam = tot / (tot + typ)
        for w, k in c.items():
            p[w] = p.get(w, 0.0) + weight * lam * k / tot
        weight *= 1 - lam
    return max(p, key=p.get)


res = {}
for q, ans, k, split, a, _ in W["exam"]:
    r = res.setdefault(f"{split}|{k}", [0, 0])
    r[0] += int(predict(q.tolist()) == ans); r[1] += 1
acc = {k: round(100 * a / n, 2) for k, (a, n) in sorted(res.items())}
print(json.dumps(acc))
json.dump({"arm": "D", "acc": acc}, open("runs/D.json", "w"), indent=1)
