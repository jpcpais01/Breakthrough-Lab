"""The rare-word rule of kinds_fast.py against the rule of kinds.py, on the same kinds.

    python tests/kinds_fast_rare.py WORDS KINDS
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, torch, numba
import data as D, kinds as K, kinds_fast as KF, fast as FA

n, C = int(sys.argv[1]), int(sys.argv[2])
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts, n)
counts = np.bincount(train, minlength=len(words))
sym = torch.from_numpy(train.astype(np.int32)).to(FA.device())
co = KF.Company(sym, counts, words)
full, end, info = co.learn(C, numba.get_num_threads(), log=lambda *a: None)
nk = co.n_known
known = co.order[:nk]
kind = np.zeros(nk + 1, dtype=np.int32)
kind[:nk] = full[known]
kind[nk] = C - 1
Nc = K.class_tables(kind, C, co.sp, co.si, co.sc)
Ck = C - 1
logR = np.log((Nc[:Ck, :Ck] + 0.5) / (Nc[:Ck, :Ck].sum(1, keepdims=True) + 0.5 * Ck))
logL = np.log((Nc[:Ck, :Ck].T + 0.5) / (Nc[:Ck, :Ck].sum(0)[:, None] + 0.5 * Ck))
old_end = K.Endings([words[i] for i in known], full[known], counts[known], Ck)
ref = np.full(len(words), -1, dtype=np.int32)
ref[known] = full[known]
K.rare_kinds(ref, train, ref[train], words, old_end, logL, logR, Ck)
print("rare spellings: %d, kinds that differ: %d" % (len(co.rare), int((ref != full).sum())))
gap = max(float(np.abs(old_end.logp(w) - end.logp(w)).max()) for w in ("blargs", "wugging", "glorped", "zzz9", "o'clockish", "re-wibble", "a"))
print("the endings rule on made-up words: largest gap %.3g" % gap)
