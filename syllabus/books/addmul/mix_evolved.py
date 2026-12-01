"""One student, two skills: the searched addition and multiplication textbooks mixed 20/80."""
import os

import core

_here = os.path.dirname(os.path.abspath(__file__))
A = core.load_book(os.path.join(_here, "..", "add", "g1_rev_letters.py"))
M = core.load_book(os.path.join(_here, "..", "mul", "g1_full.py"))
DECODE = {"marker": ";", "reverse": True}


def lesson(task, rng, tokens):
    return A.lesson(task.add, rng, tokens) if rng.random() < 0.2 else M.lesson(task.mul, rng, tokens)
