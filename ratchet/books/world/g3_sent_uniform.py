"""Full sentences, made uniform: every derivation states home, region, then one closing sentence about the region."""
DECODE = {"marker": ":"}


def lesson(task, rng, tokens):
    if rng.random() < 0.5:
        return "", task.say(rng.choice(task.facts))
    q = task.sample(rng)
    steps = [task.say(f) for f in task.chain(q)]
    if q[1] == "region":
        steps.append(f"{task.answer(q)} is the region .")
    return task.prompt(q), " ".join(steps) + " : " + task.answer(q)
