"""The home-made probes (agreement near and far, holes) for the saved transformer.

    python tests/gpt_probe.py main
"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import gpt as G, data as D, probe as PR
from frames import gaps, frames_plain

tag = sys.argv[1] if len(sys.argv) > 1 else "main"
runs = os.path.join(G.HERE, "runs")
log = json.load(open(os.path.join(runs, "gpt_%s.json" % tag)))
a = log["args"]
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
tok, ttok, htok, hfirst = G.load(a["words"])
model = G.GPT(tok.get_vocab_size(), a["d"], a["layers"], a["heads"], a["ctx"], a["drop"])
model.load_state_dict(torch.load(os.path.join(runs, "gpt_%s.pt" % tag)))
model.eval()
sc = G.Scorer(model, tok)
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
print("transformer %s, last logged step %d" % (tag, log["points"][-1]["step"]))
print(PR.line(PR.run(sc, train, words)), flush=True)
gaps(sc, train, words, per=100)
if os.environ.get('FRAMES'):
    frames_plain(sc, train, words, per=100)
