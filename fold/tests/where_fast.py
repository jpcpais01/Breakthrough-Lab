"""Where the fast counter's time goes: python tests/where_fast.py WORDS KINDS[,KINDS]   (FOLD_STREAM as usual).

Every part is timed with the card's work finished (synchronize), so the seconds add up.
The first run on a machine compiles the numba functions: run it twice and read the second.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
import data as D, fast as FA, kinds as KD, kinds_fast as KF

dev = FA.device()
sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
spent, order = {}, []


def timed(name, f):
    def g(*a, **k):
        sync()
        t = time.time()
        r = f(*a, **k)
        sync()
        if name not in spent:
            order.append(name)
        spent[name] = spent.get(name, 0.0) + time.time() - t
        return r
    return g


KF.Company.first_guess = timed("kinds: first guess", KF.Company.first_guess)
KF.Company.candidates = timed("kinds: likeliest kinds of each word", KF.Company.candidates)
KF.Company.rare_kinds = timed("kinds: rare words", KF.Company.rare_kinds)
KD.class_tables = timed("kinds: tables of the first guess", KD.class_tables)
KD.propose = timed("kinds: best kind of each word (all cores)", KD.propose)
KD.settle = timed("kinds: making the moves (one core)", KD.settle)
KF.KD = KD

threads = FA.use_cores()
n = int(sys.argv[1])
Cs = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [400]
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts, n)
torch.zeros(1, device=dev)
t0 = time.time()
sym = torch.from_numpy(train.astype(np.int32)).to(dev)
counts = np.bincount(train, minlength=len(words))
w = timed("exact words", FA.Words)(sym)
co = timed("who stands next to whom", KF.Company)(sym, counts, words)
for C in Cs:
    kind, end, info = co.learn(C, threads, log=lambda *a: None)
    tk = torch.from_numpy(kind.astype(np.int32)).to(dev)
    is_end = FA.ends(kind, words, int(kind.max()) + 1)
    g = timed("counting: sums over a kind", w.sums)(tk)
    K = timed("counting: kinds after kinds", FA.Kinds)(tk[sym.long()], torch.from_numpy(is_end).to(dev), 2 * (int(kind.max()) + 1))
    del g, K
sync()
total = time.time() - t0
print("%d words, kinds %s, %s, %d cores: %.1f s in all" % (len(train), Cs, torch.cuda.get_device_name(0) if dev.type == "cuda" else "no card", threads, total))
for k in order:
    print("  %-44s %6.1f s  %4.0f%%" % (k, spent[k], 100 * spent[k] / total))
rest = total - sum(spent.values())
print("  %-44s %6.1f s  %4.0f%%" % ("the rest", rest, 100 * rest / total))
if dev.type == "cuda":
    print("  card memory at its highest: %.1f GB" % (torch.cuda.max_memory_allocated() / 1e9))
