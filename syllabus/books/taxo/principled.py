"""Written once, with no search on this world, by applying three principles found on other skills:
  1. expose the hidden state with as few tokens as possible (stepping-stone names, not sentences);
  2. make the path uniform after any name that may be rarely seen (after a genus always comes its family);
  3. spend most lessons on derivations (30% fact statements), and ask one-step facts in the same form.
"""
DECODE = {"marker": ":"}


def stones(task, q):
    e, k = q
    g, f, o = task.path(e)
    walk = ([g] if e in task.genus_of else []) + [f] + ([o] if k in ("order", "covering") else [])
    return " ".join(walk) + " : " + task.answer(q)


def lesson(task, rng, tokens):
    if rng.random() < 0.3:
        return "", task.say(rng.choice(task.facts))
    if rng.random() < 0.06:
        g = rng.choice(task.genera)
        return f"{g} family ?", f"{task.family_of[g]} : {task.family_of[g]}"
    q = task.sample(rng)
    return task.prompt(q), stones(task, q)
