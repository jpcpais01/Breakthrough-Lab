"""Which words does the transformer guess better when it may look further back than 4 words?

Every held-out sentence read alone. For each word: bits with 4 words in sight, bits with the
whole sentence in sight. Grouped by the coarse group (of 16) of the word's kind, and by
whether the same word already stood earlier in the sentence, more than 4 words back.

    python tests/context_gain.py main [sentences]
"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, gpt as G, fold as F

tag = sys.argv[1] if len(sys.argv) > 1 else "main"
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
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
fm = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
grp = fm.gmap[2]
uni = np.bincount(train, minlength=len(words))
a = json.load(open(os.path.join(G.HERE, "runs", "gpt_%s.json" % tag)))["args"]
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
tok, ttok, htok, hfirst = G.load(a["words"])
model = G.GPT(tok.get_vocab_size(), a["d"], a["layers"], a["heads"], a["ctx"], a["drop"])
model.load_state_dict(torch.load(os.path.join(G.HERE, "runs", "gpt_%s.pt" % tag)))
model.eval()
scorer = G.Scorer(model, tok)
rows = []          # group, repeated far back, bits with 4, bits with all, bits of the kinds model, place in sentence
for s in pick:
    toks = ["."] + [words[i] for i in s]
    ball = -scorer.score_words(toks)
    ids = fm.ids(toks)
    bk = -fm.score_ids(ids)
    for j in range(1, len(toks)):
        b4 = -float(scorer.score_words(toks[max(0, j - 4):j + 1])[-1])
        rep = toks[j] in toks[1:max(1, j - 4)]
        rows.append((int(grp[fm.kind[ids[j]]]), int(rep), b4, float(ball[j - 1]), float(bk[j - 1]), j))
r = np.array(rows)
n = len(r)
print("%d words. Bits per word: transformer with 4 words in sight %.3f, with the whole sentence %.3f, kinds only %.3f" % (
    n, r[:, 2].mean(), r[:, 3].mean(), r[:, 4].mean()))
late = r[r[:, 5] > 5]
print("words past the fifth (%d): 4 words %.3f, whole sentence %.3f, kinds only %.3f" % (len(late), late[:, 2].mean(), late[:, 3].mean(), late[:, 4].mean()))
rep = late[late[:, 1] == 1]
print("of these, the word stood earlier in the sentence, more than 4 back (%d, %.1f%%): 4 words %.3f, whole %.3f, kinds %.3f; they hold %.0f%% of the gain" % (
    len(rep), 100 * len(rep) / len(late), rep[:, 2].mean(), rep[:, 3].mean(), rep[:, 4].mean(),
    100 * (rep[:, 2] - rep[:, 3]).sum() / (late[:, 2] - late[:, 3]).sum()))
tot_gain = (late[:, 2] - late[:, 3]).sum()
print("by coarse group of the word's kind (words past the fifth):")
out = []
for g in range(int(grp.max()) + 1):
    m = late[late[:, 0] == g]
    if len(m) == 0:
        continue
    mem = np.nonzero(grp[fm.kind[:len(uni)]] == g)[0]
    top = " ".join(words[i] for i in mem[np.argsort(-uni[mem])][:8])
    out.append(((m[:, 2] - m[:, 3]).sum() / tot_gain, len(m) / len(late), m[:, 2].mean(), m[:, 3].mean(), m[:, 4].mean(), top))
for sh, fr, b4, ba, bk, top in sorted(out, reverse=True):
    print("  %4.0f%% of the gain, %4.1f%% of the words | 4 words %.2f  whole %.2f  kinds %.2f | %s" % (100 * sh, 100 * fr, b4, ba, bk, top))
