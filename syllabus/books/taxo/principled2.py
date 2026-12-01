"""Second attempt on the taxonomy, written after the first world taught a fourth principle:
  4. show every base fact in every place it will be used, in question form, cutting a derivation off where
     the forbidden conclusion would begin. No separate fact sentences.
Still no search on this world: this file was written once and run."""
DECODE = {"marker": ":"}
S_KINDS = ["family", "order", "habitat", "diet", "covering"]
G_KINDS = ["order", "diet", "covering"]


def stones(task, q):
    e, k = q
    g, f, o = task.path(e)
    walk = ([g] if e in task.genus_of else []) + [f] + ([o] if k in ("order", "covering") else [])
    return " ".join(walk) + " : " + task.answer(q)


def lesson(task, rng, tokens):
    u = rng.random()
    if u < 0.20:  # every species: first stepping stone
        s = rng.choice(task.species)
        return f"{s} {rng.choice(S_KINDS)} ?", task.genus_of[s], True
    if u < 0.26:  # every genus, as the subject of a question: first stepping stone
        g = rng.choice(task.genera)
        return f"{g} {rng.choice(G_KINDS)} ?", task.family_of[g], True
    if u < 0.32:  # every genus, in the middle of a derivation about an unnamed species (written "every")
        g = rng.choice(task.genera)
        return f"every {rng.choice(S_KINDS)} ? {g}", task.family_of[g], True
    if u < 0.36:  # every genus's own property, reached through an unnamed species
        g = rng.choice(task.genera)
        return f"every habitat ? {g}", f"{task.family_of[g]} : {task.habitat[g]}"
    q = task.sample(rng)
    return task.prompt(q), stones(task, q)
