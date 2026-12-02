"""Held-out bits and the home-made probes for a saved correction network (no exam).

    python tests/rest_probe.py runs/rest_x.pt [reg] [hidden] [layers]
"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, rest as R, probe as PR
from frames import gaps, frames

path = sys.argv[1]
reg = int(sys.argv[2]) if len(sys.argv) > 2 else 0
hidden = int(sys.argv[3]) if len(sys.argv) > 3 else 512
layers = int(sys.argv[4]) if len(sys.argv) > 4 else 1
torch.set_num_threads(1)
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
half = len(train) // 2
grp = np.zeros(model.NI + 1, dtype=np.int32)
grp[:model.C] = np.load(os.path.join(D.DATA, "coarse_%d_%d_64.npy" % (half, 400)))
net = R.Net(model.C, 12, 32, hidden, layers, 0.0, 128 if reg else 0)
net.load_state_dict(torch.load(path))
rest = R.Rest(model, net, 12, grp)
h2 = held[len(held) // 2:]
print("bits per kind %.4f (kinds alone %.4f)" % (-rest.kind_logs(h2).mean(), -model.kind_logs(h2).mean()), flush=True)
print(PR.line(PR.run(rest, train, words)), flush=True)
if os.environ.get("FRAMES"):
    frames(rest, train, words, per=100)
gaps(rest, train, words, per=100)
