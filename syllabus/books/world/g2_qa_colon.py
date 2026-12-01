"""As g2_qa, but one-step answers also end with ': answer', so every lesson finishes the same way."""
DECODE = {"marker": ":"}
ASK = {"lives": "home", "lies": "region"}


def lesson(task, rng, tokens):
    if rng.random() < 0.5:
        k, s, o = rng.choice(task.facts)
        return f"{s} {ASK.get(k, k)} ?", ": " + o
    q = task.sample(rng)
    return task.prompt(q), " ".join(f[2] for f in task.chain(q)[:-1]) + " : " + task.answer(q)
