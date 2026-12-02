"""Score the saved transformer on a BLiMP half (the test half is looked at once, at the end).

    python tests/gpt_exam.py main test
"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import gpt as G

tag = sys.argv[1] if len(sys.argv) > 1 else "main"
half = sys.argv[2] if len(sys.argv) > 2 else "test"
runs = os.path.join(G.HERE, "runs")
log = json.load(open(os.path.join(runs, "gpt_%s.json" % tag)))
a = log["args"]
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
tok, ttok, htok, hfirst = G.load(a["words"])
model = G.GPT(tok.get_vocab_size(), a["d"], a["layers"], a["heads"], a["ctx"], a["drop"])
model.load_state_dict(torch.load(os.path.join(runs, "gpt_%s.pt" % tag)))
model.eval()
t0 = time.time()
res = G.blimp(G.Scorer(model, tok), half)
print("transformer %s, BLiMP %s: %.4f (%.0f s)" % (tag, half, res["MEAN"], time.time() - t0))
json.dump(res, open(os.path.join(runs, "gpt_%s_blimp_%s.json" % (tag, half)), "w"), indent=1)
