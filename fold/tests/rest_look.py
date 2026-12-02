"""One look at BLiMP dev for a saved correction network, with the changes per family against kinds only.

    python tests/rest_look.py name runs/rest_x.pt [hidden] [layers] [ctx] [d]
"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, rest as R

name, path = sys.argv[1], sys.argv[2]
hidden = int(sys.argv[3]) if len(sys.argv) > 3 else 512
layers = int(sys.argv[4]) if len(sys.argv) > 4 else 1
ctx = int(sys.argv[5]) if len(sys.argv) > 5 else 12
d = int(sys.argv[6]) if len(sys.argv) > 6 else 32
torch.set_num_threads(1)
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
net = R.Net(model.C, ctx, d, hidden, layers)
net.load_state_dict(torch.load(path))
rest = R.Rest(model, net, ctx)
t0 = time.time()
res = F.blimp(rest, "dev")
print("%s: BLiMP dev %.4f (%.0f s)" % (name, res["MEAN"], time.time() - t0), flush=True)
ref = json.load(open(os.path.join(F.HERE, "runs", "fold_final_off_9800k.json")))["blimp_dev"]
ch = sorted(((res[k] - ref[k], k) for k in ref if k != "MEAN"))
for dl, k in ch[:12] + ch[-25:]:
    print("   %+.2f  %.2f  %s" % (dl, res[k], k))
with open(os.path.join(F.HERE, "runs", "dev_looks.jsonl"), "a") as f:
    f.write(json.dumps({"name": name, "rest": path, "blimp_dev": res}) + "\n")
