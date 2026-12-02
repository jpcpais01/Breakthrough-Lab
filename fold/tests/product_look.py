"""One look at BLiMP dev for the product back-off, with the changes per family against kinds only.

    python tests/product_look.py name a w reach w_far [left]
"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, product as P

name = sys.argv[1]
a, w, reach, w_far = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
left = int(sys.argv[6]) if len(sys.argv) > 6 else 0
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
t0 = time.time()
v = P.Product(model, train, a, w, reach, 2, 2, w_far, None, left)
print("pair tables counted in %.1f s" % (time.time() - t0), flush=True)
h2 = held[len(held) // 2:]
print("held-out half: %.4f bits per kind (kinds only %.4f)" % (-v.kind_logs(h2).mean(), -model.kind_logs(h2).mean()), flush=True)
print("held-out: %.4f bits per word (kinds only %.4f)" % (F.held_bits(v, held), F.held_bits(model, held)), flush=True)
t0 = time.time()
res = F.blimp(v, "dev")
print("%s: BLiMP dev %.4f (%.0f s)" % (name, res["MEAN"], time.time() - t0), flush=True)
ref = json.load(open(os.path.join(F.HERE, "runs", "fold_final_off_9800k.json")))["blimp_dev"]
ch = sorted(((res[k] - ref[k], k) for k in ref if k != "MEAN"))
for dl, k in ch[:12] + ch[-25:]:
    print("   %+.2f  %.2f  %s" % (dl, res[k], k))
with open(os.path.join(F.HERE, "runs", "dev_looks.jsonl"), "a") as f:
    f.write(json.dumps({"name": name, "product": [a, w, reach, w_far, left], "blimp_dev": res}) + "\n")
