"""A small invented world written in simple English.

400 people live in 80 towns, towns lie in 16 regions, each region has a crop, a language
and a ruler. Base facts are one-step statements ("Miro lives in Tavos ."). The exam asks
conclusions that need two or three steps ("Miro crop ?") about people and towns for whom
no conclusion was ever shown. Their base facts are teachable; their conclusions are not.
"""
import random

from core import SPECIALS, stable_hash

SYL = "ka mi ro ten va lo shu be dar el fin go hul is jo ky lan mor nu op pra qui ras sol tar um vel wyn xa yor zed".split()
WORDS = (". ? : ; , -> = so then and because therefore since thus is in of the a its which who what where every if rule "
         "lives lies grows speaks obeys town region person crop language ruler home answer fact step via").split()
CROPS = "barley rice maize rye millet oats lentil flax".split()
LANGS = "Velic Ostran Kumri Dalesh Narric Pello Sumbar Ightish".split()
VERB = {"crop": "grows", "language": "speaks", "ruler": "obeys"}
PERSON_KINDS = ["region", "crop", "language", "ruler"]
TOWN_KINDS = ["crop", "language", "ruler"]


def make_names(rng, n, taken):
    out = []
    while len(out) < n:
        w = "".join(rng.choice(SYL) for _ in range(rng.choice((2, 2, 3)))).capitalize()
        if w not in taken:
            taken.add(w)
            out.append(w)
    return out


class WorldTask:
    name, max_len = "world", 48

    def __init__(self, seed=2026, scale=1):
        rng = random.Random(seed)
        n_r = 16 * scale
        taken = set(CROPS) | set(LANGS) | {w.capitalize() for w in WORDS}
        self.people = make_names(rng, 400 * scale, taken)
        self.towns = make_names(rng, 80 * scale, taken)
        self.regions = make_names(rng, n_r, taken)
        self.rulers = make_names(rng, n_r, taken)
        self.town_of = {p: rng.choice(self.towns) for p in self.people}
        order = self.towns[:]
        rng.shuffle(order)
        self.region_of = {t: self.regions[i % n_r] for i, t in enumerate(order)}
        crops, langs, rulers = CROPS * 2 * scale, LANGS * 2 * scale, self.rulers[:]
        rng.shuffle(crops), rng.shuffle(langs), rng.shuffle(rulers)
        self.attr = {r: {"crop": crops[i], "language": langs[i], "ruler": rulers[i]} for i, r in enumerate(self.regions)}
        self.vocab = SPECIALS + self.people + self.towns + self.regions + self.rulers + CROPS + LANGS + WORDS
        self.stoi = {w: i for i, w in enumerate(self.vocab)}
        assert len(self.stoi) == len(self.vocab)
        # base facts: (kind, subject, object)
        self.facts = [("lives", p, self.town_of[p]) for p in self.people]
        self.facts += [("lies", t, self.region_of[t]) for t in self.towns]
        self.facts += [(k, r, self.attr[r][k]) for r in self.regions for k in VERB]
        # held-out entities and the conclusions that must never be shown about them
        self.which = {}
        for p in self.people:
            h = stable_hash("w:" + p) % 10
            self.which[p] = 0 if h < 2 else 1 if h < 4 else 2
        for t in self.towns:
            h = stable_hash("w:" + t) % 20
            self.which[t] = 0 if h < 3 else 1 if h < 6 else 2
        self.queries = [(p, k) for p in self.people for k in PERSON_KINDS] + [(t, k) for t in self.towns for k in TOWN_KINDS]
        self.secret = {e: {self.answer((e, k)) for k in (PERSON_KINDS if e in self.town_of else TOWN_KINDS)}
                       for e, w in self.which.items() if w < 2}
        erng = random.Random(seed + 1)
        self.val = [q for q in self.queries if self.which[q[0]] == 0]
        self.final = [q for q in self.queries if self.which[q[0]] == 1]
        self.teachable = [q for q in self.queries if self.which[q[0]] == 2]
        erng.shuffle(self.val), erng.shuffle(self.final)

    # --- canonical exam form
    def prompt(self, q):
        return f"{q[0]} {q[1]} ?"

    def answer(self, q):
        e, k = q
        t = self.town_of.get(e, e)
        r = self.region_of[t]
        return r if k == "region" else self.attr[r][k]

    def sample(self, rng):
        return rng.choice(self.teachable)

    # --- helpers a textbook may use
    def chain(self, q):
        """The base facts that lead to the answer, in order."""
        e, k = q
        steps = []
        if e in self.town_of:
            steps.append(("lives", e, self.town_of[e]))
            e = self.town_of[e]
        steps.append(("lies", e, self.region_of[e]))
        if k != "region":
            steps.append((k, self.region_of[e], self.attr[self.region_of[e]][k]))
        return steps

    @staticmethod
    def say(fact):
        k, s, o = fact
        return f"{s} lives in {o} ." if k == "lives" else f"{s} lies in {o} ." if k == "lies" else f"{s} {VERB[k]} {o} ."

    def encode(self, s):
        return [self.stoi[w] for w in s.split()]

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids)

    def leaks(self, prompt, target):
        toks = set((prompt + " " + target).split())
        return any(self.secret[e] & toks for e in toks if e in self.secret)
