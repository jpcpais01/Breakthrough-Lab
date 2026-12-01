"""Two chapters in one library: the human sentence textbooks for the invented world and for the taxonomy, half and half."""
import os

import core

_here = os.path.dirname(os.path.abspath(__file__))
PARTS = [core.load_book(os.path.join(_here, "..", "world", "chain.py")),
         core.load_book(os.path.join(_here, "..", "taxo", "sent.py"))]
DECODE = {"marker": ":"}


def lesson(task, rng, tokens):
    i = rng.randrange(2)
    return PARTS[i].lesson(task.parts[i], rng, tokens)
