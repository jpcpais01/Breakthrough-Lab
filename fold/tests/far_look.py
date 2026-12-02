"""One look at BLiMP dev for saved far-word tables, with the changes per family against kinds only.

    python tests/far_look.py name data/far_x.npz [pair]
"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, far as FA, probe as PR
from frames import gaps

name, path = sys.argv[1], sys.argv[2]
pair = int(sys.argv[3]) if len(sys.argv) > 3 else 1
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
z = np.load(path)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
far = FA.Far(model, z["L"], z["G"], bool(pair))
h2 = held[len(held) // 2:]
print("bits per kind %.4f (kinds alone %.4f)" % (-far.kind_logs(h2).mean(), -model.kind_logs(h2).mean()), flush=True)
print(PR.line(PR.run(far, train, words)), flush=True)
if os.environ.get("FRAMES"):
    from frames import frames
    frames(far, train, words, per=100)
gaps(far, train, words, per=100)
if os.environ.get("NOLOOK"):
    sys.exit()
t0 = time.time()
res = F.blimp(far, "dev")
print("%s: BLiMP dev %.4f (%.0f s)" % (name, res["MEAN"], time.time() - t0), flush=True)
ref = json.load(open(os.path.join(F.HERE, "runs", "fold_final_off_9800k.json")))["blimp_dev"]
ch = sorted(((res[k] - ref[k], k) for k in ref if k != "MEAN"))
for d, k in ch[:10] + ch[-22:]:
    print("   %+.2f  %.2f  %s" % (d, res[k], k))
with open(os.path.join(F.HERE, "runs", "dev_looks.jsonl"), "a") as f:
    f.write(json.dumps({"name": name, "far": path, "blimp_dev": res}) + "\n")
