"""Written by evolve.py. See evo_lib.py for what the lesson types mean."""
from evo_lib import make

DECODE = {"marker": ":"}
GENOME = {'lives': 0.1895, 'lies': 0.076, 'attr': 0.09, 'derive': 0.25, 'cut_p1': 0.1, 'cut_t1': 0, 'cut_p2': 0.1, 'ph_town': 0.1, 'ph_full': 0.05, 'qa': 0.1, 'factq': 0.1, 'style': 'stones', 'uniform': False}
lesson = make(GENOME)
