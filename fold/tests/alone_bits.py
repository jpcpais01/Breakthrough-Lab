"""Bits per word on the held-out text when every sentence is read alone, as on the exam.

The transformer's held-out number lets it see 64 or more pieces before each word, across
sentences; the counting models see at most four words back. On the exam every sentence
stands alone. This measures both that way.

    python tests/alone_bits.py gpt main [sentences]
    python tests/alone_bits.py kinds [sentences]
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D

who = sys.argv[1]
fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
ends = set(i for i, w in enumerate(words) if w in (".", "?", "!"))
sents, cur = [], []
for i in held.tolist():
    cur.append(i)
    if i in ends:
        sents.append(cur)
        cur = []
if who == "gpt":
    import json, torch, gpt as G
    tag = sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else len(sents)
    a = json.load(open(os.path.join(G.HERE, "runs", "gpt_%s.json" % tag)))["args"]
    torch.set_num_threads(int(os.environ.get("THREADS", "2")))
    tok, ttok, htok, hfirst = G.load(a["words"])
    model = G.GPT(tok.get_vocab_size(), a["d"], a["layers"], a["heads"], a["ctx"], a["drop"])
    model.load_state_dict(torch.load(os.path.join(G.HERE, "runs", "gpt_%s.pt" % tag)))
    model.eval()
    scorer = G.Scorer(model, tok)
    print("with the text before it in sight: %.4f bits per word" % G.held_bits(model, htok, hfirst), flush=True)
else:
    import fold as F
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else len(sents)
    scorer = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
    print("with the words before it in sight: %.4f bits per word" % F.held_bits(scorer, held), flush=True)
t0 = time.time()
tot, n = 0.0, 0
by_len = {}
for s in sents[:limit]:
    b = -float(scorer.score_words(["."] + [words[i] for i in s]).sum())
    tot += b
    n += len(s)
    k = min(len(s) // 5, 6)
    x = by_len.setdefault(k, [0.0, 0])
    x[0] += b
    x[1] += len(s)
print("%s, %d sentences read alone: %.4f bits per word (%.0f s)" % (who, min(limit, len(sents)), tot / n, time.time() - t0), flush=True)
print("by sentence length: " + "  ".join("%d+ words %.2f" % (5 * k, v[0] / v[1]) for k, v in sorted(by_len.items())))
