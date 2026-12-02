"""How much of the transformer's prediction comes from how far back it may look.

Every held-out sentence is read alone, and each word is guessed from at most K words before
it (K = 1, 2, 4, 8, all). The counting models look 4 words back, so K = 4 is the transformer
on counting's own ground.

    python tests/context_bits.py main [sentences]
"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, gpt as G

tag = sys.argv[1] if len(sys.argv) > 1 else "main"
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
ends = set(i for i, w in enumerate(words) if w in (".", "?", "!"))
sents, cur = [], []
for i in held.tolist():
    cur.append(i)
    if i in ends:
        sents.append(cur)
        cur = []
rng = np.random.RandomState(0)
pick = [sents[k] for k in rng.permutation(len(sents))[:limit]]
a = json.load(open(os.path.join(G.HERE, "runs", "gpt_%s.json" % tag)))["args"]
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
tok, ttok, htok, hfirst = G.load(a["words"])
model = G.GPT(tok.get_vocab_size(), a["d"], a["layers"], a["heads"], a["ctx"], a["drop"])
model.load_state_dict(torch.load(os.path.join(G.HERE, "runs", "gpt_%s.pt" % tag)))
model.eval()
scorer = G.Scorer(model, tok)
n = sum(len(s) for s in pick)
print("%d sentences, %d words" % (len(pick), n), flush=True)
for K in (1, 2, 4, 8, 0):
    t0 = time.time()
    tot = 0.0
    late = [0.0, 0]
    for s in pick:
        toks = ["."] + [words[i] for i in s]
        if K == 0:
            b = -scorer.score_words(toks)
            tot += float(b.sum())
            late[0] += float(b[5:].sum())
            late[1] += max(0, len(b) - 5)
            continue
        for j in range(1, len(toks)):
            b = -float(scorer.score_words(toks[max(0, j - K):j + 1])[-1])
            tot += b
            if j > 5:
                late[0] += b
                late[1] += 1
    print("looks back %s: %.4f bits per word | words past the fifth of their sentence: %.4f (%.0f s)" % (
        "over the whole sentence" if K == 0 else "%d words" % K, tot / n, late[0] / max(1, late[1]), time.time() - t0), flush=True)
