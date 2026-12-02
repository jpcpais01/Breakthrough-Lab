"""One look at the BLiMP dev half (the rules allow 12 logged versions in all). Every call is
written to runs/dev_looks.jsonl; DEVLOG.md lists them.

    python tests/dev_look.py name rules.npy|off [trust] [words_say]
"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F

name, path = sys.argv[1], sys.argv[2]
trust = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
wv = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None if path == "off" else np.load(path), trust=trust, log=lambda *a: None)
model.words_say = wv
t0 = time.time()
res = F.blimp(model, "dev")
ref = json.load(open(os.path.join(F.HERE, "runs", "fold_v1_9800k.json")))["blimp_dev"]
print("%s: BLiMP dev %.4f (v1 without folding %.4f), %.0f s" % (name, res["MEAN"], ref["MEAN"], time.time() - t0))
for k in sorted(res, key=lambda k: res[k] - ref.get(k, 0)):
    if k != "MEAN" and abs(res[k] - ref[k]) >= 0.03:
        print("   %+5.2f  %.2f -> %.2f  %s" % (res[k] - ref[k], ref[k], res[k], k))
with open(os.path.join(F.HERE, "runs", "dev_looks.jsonl"), "a") as f:
    f.write(json.dumps({"name": name, "rules": path, "trust": trust, "words_say": wv, "blimp_dev": res}) + "\n")
