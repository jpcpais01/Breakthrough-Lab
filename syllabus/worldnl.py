"""The invented world again, but the exam is asked in varied English.

Every question kind has four phrasings, with the name at the start, the middle or the end.
The exam asks each held-out question in one fixed phrasing (picked by a hash), so a student
must cope with all four. Facts, held-out sets and the leak rule are those of world.py.
"""
from core import SPECIALS, stable_hash
from world import WorldTask, WORDS

NOUN_VERB = {"crop": ("grow", "grown", "grows"), "language": ("speak", "spoken", "speaks"), "ruler": ("obey", "obeyed", "obeys")}
EXTRA = "what which does by name grow grown speak spoken obey obeyed holds someone".split()


class WorldNL(WorldTask):
    name, max_len, n_phrasings = "worldnl", 56, 4

    def __init__(self):
        super().__init__()
        self.vocab = self.vocab + [w for w in EXTRA if w not in self.vocab]
        self.stoi = {w: i for i, w in enumerate(self.vocab)}

    def phrase(self, e, k, i):
        if k == "region":
            return (f"what region is {e} in ?", f"which region holds {e} ?", f"{e} is in what region ?", f"name the region of {e} .")[i]
        base, part, third = NOUN_VERB[k]
        return (f"what {k} does {e} {base} ?", f"which {k} is {part} by {e} ?", f"{e} {third} what {k} ?", f"name the {k} of {e} .")[i]

    def prompt(self, q):
        return self.phrase(q[0], q[1], stable_hash("nl:" + q[0] + q[1]) % 4)
