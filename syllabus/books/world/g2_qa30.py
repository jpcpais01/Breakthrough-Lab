"""Fewer fact lessons (30%). Stepping-stone derivations, and base facts taught as one-step questions in the same form the derivations use them."""
DECODE = {"marker": ":"}
ASK = {"lives": "home", "lies": "region"}
P_FACT = 0.3


def lesson(task, rng, tokens):
    if rng.random() < P_FACT:
        k, s, o = rng.choice(task.facts)
        return f"{s} {ASK.get(k, k)} ?", o
    q = task.sample(rng)
    return task.prompt(q), " ".join(f[2] for f in task.chain(q)[:-1]) + " : " + task.answer(q)
