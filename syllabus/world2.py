"""A second invented world, built to test whether teaching principles found elsewhere transfer.

A taxonomy: 320 species in 64 genera, 16 families, 4 orders. Properties attach at different
levels (habitat to the genus, diet to the family, covering to the order), so conclusions need
two, three or four steps. Held out: every conclusion about 40% of species and 30% of genera.
"""
import random

from core import SPECIALS, stable_hash
from world import SYL, WORDS, make_names

HABITATS = "marsh dune reef tundra canopy cave steppe delta".split()
DIETS = "seeds insects fish leaves nectar carrion".split()
COVERS = "fur feathers scales shell".split()
EXTRA = "belongs to falls under eats has genus family order habitat diet covering".split()
SAY = {"genus": "{} is a {} .", "family": "{} belongs to {} .", "order": "{} falls under {} .",
       "habitat": "{} lives in {} .", "diet": "{} eats {} .", "covering": "{} has {} ."}
SPECIES_KINDS = ["family", "order", "habitat", "diet", "covering"]
GENUS_KINDS = ["order", "diet", "covering"]


class TaxoTask:
    name, max_len = "taxo", 56

    def __init__(self, seed=4052):
        rng = random.Random(seed)
        taken = set(HABITATS + DIETS + COVERS) | {w.capitalize() for w in WORDS + EXTRA}
        self.species = make_names(rng, 320, taken)
        self.genera = make_names(rng, 64, taken)
        self.families = make_names(rng, 16, taken)
        self.orders = make_names(rng, 4, taken)
        self.genus_of = {s: rng.choice(self.genera) for s in self.species}
        g, f = self.genera[:], self.families[:]
        rng.shuffle(g), rng.shuffle(f)
        self.family_of = {x: self.families[i % 16] for i, x in enumerate(g)}
        self.order_of = {x: self.orders[i % 4] for i, x in enumerate(f)}
        self.habitat = {x: rng.choice(HABITATS) for x in self.genera}
        self.diet = {x: rng.choice(DIETS) for x in self.families}
        covers = COVERS[:]
        rng.shuffle(covers)
        self.covering = dict(zip(self.orders, covers))
        words = list(dict.fromkeys(WORDS + EXTRA))
        self.vocab = SPECIALS + self.species + self.genera + self.families + self.orders + HABITATS + DIETS + COVERS + words
        self.stoi = {w: i for i, w in enumerate(self.vocab)}
        assert len(self.stoi) == len(self.vocab)
        self.facts = [("genus", s, self.genus_of[s]) for s in self.species]
        self.facts += [("family", x, self.family_of[x]) for x in self.genera] + [("habitat", x, self.habitat[x]) for x in self.genera]
        self.facts += [("order", x, self.order_of[x]) for x in self.families] + [("diet", x, self.diet[x]) for x in self.families]
        self.facts += [("covering", x, self.covering[x]) for x in self.orders]
        self.which = {}
        for s in self.species:
            h = stable_hash("t:" + s) % 10
            self.which[s] = 0 if h < 2 else 1 if h < 4 else 2
        for x in self.genera:
            h = stable_hash("t:" + x) % 20
            self.which[x] = 0 if h < 3 else 1 if h < 6 else 2
        self.queries = [(s, k) for s in self.species for k in SPECIES_KINDS] + [(x, k) for x in self.genera for k in GENUS_KINDS]
        self.secret = {e: {self.answer((e, k)) for k in (SPECIES_KINDS if e in self.genus_of else GENUS_KINDS)}
                       for e, w in self.which.items() if w < 2}
        erng = random.Random(seed + 1)
        self.val = [q for q in self.queries if self.which[q[0]] == 0]
        self.final = [q for q in self.queries if self.which[q[0]] == 1]
        self.teachable = [q for q in self.queries if self.which[q[0]] == 2]
        erng.shuffle(self.val), erng.shuffle(self.final)

    def path(self, e):
        """(genus, family, order) for a species or genus."""
        g = self.genus_of.get(e, e)
        f = self.family_of[g]
        return g, f, self.order_of[f]

    def prompt(self, q):
        return f"{q[0]} {q[1]} ?"

    def answer(self, q):
        g, f, o = self.path(q[0])
        return {"family": f, "order": o, "habitat": self.habitat[g], "diet": self.diet[f], "covering": self.covering[o]}[q[1]]

    def sample(self, rng):
        return rng.choice(self.teachable)

    def chain(self, q):
        e, k = q
        g, f, o = self.path(e)
        steps = [("genus", e, g)] if e in self.genus_of else []
        if k == "habitat":
            return steps + [("habitat", g, self.habitat[g])]
        steps.append(("family", g, f))
        if k == "diet":
            steps.append(("diet", f, self.diet[f]))
        if k in ("order", "covering"):
            steps.append(("order", f, o))
        if k == "covering":
            steps.append(("covering", o, self.covering[o]))
        return steps

    @staticmethod
    def say(fact):
        return SAY[fact[0]].format(fact[1], fact[2])

    def encode(self, s):
        return [self.stoi[w] for w in s.split()]

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids)

    def leaks(self, prompt, target):
        toks = set((prompt + " " + target).split())
        return any(self.secret[e] & toks for e in toks if e in self.secret)
