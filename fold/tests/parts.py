"""Per BLiMP dev family, for kinds only: how often right, and the mean margin (good - bad, bits)
split into the kind part and the word-inside-the-kind part. No new look: the same model as look 8.

    python tests/parts.py
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
rows = []
for name, pairs in D.blimp_pairs("dev").items():
    ok = 0; mk = 0.0; mw = 0.0; same = 0
    for good, bad in pairs:
        ig, ib = model.ids(["."] + good), model.ids(["."] + bad)
        pg = np.empty((len(ig) - 1, 2)); pb = np.empty((len(ib) - 1, 2))
        g = model.score_ids(ig, pg).sum(); b = model.score_ids(ib, pb).sum()
        ok += g > b
        mk += pg[:, 0].sum() - pb[:, 0].sum(); mw += pg[:, 1].sum() - pb[:, 1].sum()
        same += len(ig) == len(ib) and bool((model.kind[ig] == model.kind[ib]).all())
    n = len(pairs)
    rows.append((ok / n, mk / n, mw / n, same / n, name))
for r in sorted(rows):
    print("%.2f  kind %+6.2f  word %+6.2f  same kinds %.2f  %s" % r)
json.dump(rows, open(os.path.join(F.HERE, "runs", "parts_dev.json"), "w"))
