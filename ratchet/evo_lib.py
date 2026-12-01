"""A small grammar of lesson types for the invented world. A textbook is a 'genome': a weight for each lesson type
plus two switches. evolve.py searches over genomes with no human in the loop; this file only turns a genome into lessons.

Lesson types (weights):
  lives, lies, attr   a base fact as a sentence, by kind of fact
  derive              a teachable question with its derivation and answer
  cut_p1, cut_t1      any person / any town as the subject of a question, derivation cut off after its first step
  cut_p2              any person, derivation cut off after two steps
  ph_town             an unnamed person and a town, cut off after the town's region
  ph_full             an unnamed person in a random town, full derivation and answer
  qa                  a teachable question answered directly, no derivation
  factq               a base fact as a one-step question and answer
Switches:
  style    'sent' (steps as sentences) or 'stones' (only the names along the way)
  uniform  True: every derivation walks town then region and ends ': answer'; False: shortest path for each question
"""
WEIGHTS = ["lives", "lies", "attr", "derive", "cut_p1", "cut_t1", "cut_p2", "ph_town", "ph_full", "qa", "factq"]
KP = ["region", "crop", "language", "ruler"]
KT = ["crop", "language", "ruler"]
HUMAN = dict(lives=0.379, lies=0.076, attr=0.045, derive=0.5, cut_p1=0, cut_t1=0, cut_p2=0, ph_town=0, ph_full=0,
             qa=0, factq=0, style="sent", uniform=False)  # the same lessons as books/world/chain.py


def make(G):
    names = [k for k in WEIGHTS if G.get(k, 0) > 0]
    weights = [G[k] for k in names]
    sent, uni = G["style"] == "sent", G["uniform"]

    def render(task, facts):
        return " ".join(task.say(f) for f in facts) if sent else " ".join(f[2] for f in facts)

    def steps(task, e, k, town=None):
        """Facts walked for subject e (a person, a town, or an unnamed person living in `town`)."""
        t = town or task.town_of.get(e)
        walk = ([("lives", e, t)] if t else []) + [("lies", t or e, task.region_of[t or e])]
        r = walk[-1][2]
        if uni:
            return walk
        if k != "region":
            walk = walk + [(k, r, task.attr[r][k])]
        return walk if sent else walk[:-1]

    def answer(task, e, k, town=None):
        r = task.region_of[town or task.town_of.get(e, e)]
        return r if k == "region" else task.attr[r][k]

    by_kind = {}

    def lesson(task, rng, tokens):
        if not by_kind:
            for f in task.facts:
                by_kind.setdefault("lives" if f[0] == "lives" else "lies" if f[0] == "lies" else "attr", []).append(f)
        kind = rng.choices(names, weights)[0]
        if kind in by_kind:
            return "", task.say(rng.choice(by_kind[kind]))
        if kind == "derive":
            e, k = task.sample(rng)
            return task.prompt((e, k)), (render(task, steps(task, e, k)) + " : " + answer(task, e, k)).strip()
        if kind == "qa":
            q = task.sample(rng)
            return task.prompt(q), ": " + task.answer(q)
        if kind == "factq":
            f, s, o = rng.choice(task.facts)
            return f"{s} {'town' if f == 'lives' else 'region' if f == 'lies' else f} ?", ": " + o
        if kind in ("cut_p1", "cut_p2"):
            p, k = rng.choice(task.people), rng.choice(KP)
            walk = [("lives", p, task.town_of[p]), ("lies", task.town_of[p], task.region_of[task.town_of[p]])]
            return task.prompt((p, k)), render(task, walk[:1 if kind == "cut_p1" else 2]), True
        if kind == "cut_t1":
            t = rng.choice(task.towns)
            return task.prompt((t, rng.choice(KT))), render(task, [("lies", t, task.region_of[t])]), True
        t, k = rng.choice(task.towns), rng.choice(KP)
        first = render(task, [("lives", "person", t)])
        if kind == "ph_town":
            return f"person {k} ? {first}", render(task, [("lies", t, task.region_of[t])]), True
        rest = steps(task, "person", k, town=t)[1:]
        return f"person {k} ?", (first + " " + render(task, rest)).strip() + " : " + answer(task, "person", k, town=t)

    return lesson
