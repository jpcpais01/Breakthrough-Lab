"""Two chapters in one library: the every-role textbooks for the invented world and for the taxonomy, half and half."""
import os

import core

_here = os.path.dirname(os.path.abspath(__file__))
PARTS = [core.load_book(os.path.join(_here, "..", "world", "g6_every_role.py")),
         core.load_book(os.path.join(_here, "..", "taxo", "principled2.py"))]
DECODE = {"marker": ":"}


def lesson(task, rng, tokens):
    i = rng.randrange(2)
    return PARTS[i].lesson(task.parts[i], rng, tokens)
