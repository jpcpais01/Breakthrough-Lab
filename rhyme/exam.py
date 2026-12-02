"""The stream and the exams of the Rhyme race, the same for every contestant.

A contestant is any object with
    read(tokens)  -> log2 P of each token, each predicted before it is taken in
    score(tokens) -> frozen log2 P of tokens[1:], given tokens[0] as the start
"""
import os
import json
import numpy as np
from common import (DATA, HERE, N_PROBE_WORDS, UNK, build_vocab, encode, encode_lines,
                    interleave, load_blimp, probe_word, read_lines, tokenize)

CHECKPOINTS = (10_000, 100_000, 1_000_000, 10_000_000)
N_FACTS = 100
FACT_GAP = 1_000_000          # facts sit this many words before the end of the full stream

# ---------------------------------------------------------------- stream

def base_stream(stage="A", total=10_000_000):
    """The encoded stream without facts, its line starts and the vocabulary. Cached."""
    cache = os.path.join(DATA, "stream%s.npz" % stage)
    vfile = os.path.join(DATA, "vocab%s.json" % stage)
    if os.path.exists(cache) and os.path.exists(vfile):
        z = np.load(cache)
        return z["sym"], z["starts"], json.load(open(vfile))
    if stage == "A":
        a, na = read_lines(os.path.join(DATA, "aochildes.txt"))
        b, nb = read_lines(os.path.join(DATA, "wikipedia1.txt"), max_words=total - na)
        lines = interleave(a, b)
    else:
        from babylm import babylm_lines
        lines = babylm_lines(total)
    itos, stoi = build_vocab(lines)
    sym = encode_lines(lines, stoi)
    starts = np.zeros(len(lines) + 1, dtype=np.int64)
    np.cumsum([len(t) for t in lines], out=starts[1:])
    np.savez(cache, sym=sym, starts=starts)
    json.dump(itos, open(vfile, "w"))
    return sym, starts, itos


FACT_TEMPLATES = (
    "{a} lives in {b} .",
    "the dog of {a} is called {b} .",
    "{a} likes to eat {b} .",
    "the best friend of {a} is {b} .",
)


def facts(stoi):
    """100 invented facts. Each: (sentence ids, question ids, right id, wrong id)."""
    out = []
    for i in range(N_FACTS):
        tpl = FACT_TEMPLATES[i % 4]
        a, b = probe_word(2 * i), probe_word(2 * i + 1)
        j = (i + 4) % N_FACTS                    # another fact of the same template
        wrong = probe_word(2 * j + 1)
        sent = tpl.format(a=a, b=b).split()
        q = ["."] + tpl[:tpl.index("{b}")].format(a=a).split()
        out.append((encode(sent, stoi), encode(q, stoi), stoi[b], stoi[wrong]))
    return out


def make_stream(sym, starts, stoi, n_words, with_facts=True):
    """The first n_words of the base stream, with the facts told once near the end."""
    n_words = min(n_words, len(sym))
    last_line = int(np.searchsorted(starts, n_words, side="right")) - 1
    end = int(starts[last_line])
    if not with_facts:
        return sym[:end].copy()
    gap = FACT_GAP if n_words >= 5 * FACT_GAP else n_words // 10
    first = int(np.searchsorted(starts, end - gap))
    fs = facts(stoi)
    step = max(1, min(20, (last_line - first) // (2 * N_FACTS)))
    parts, at = [], 0
    for i, f in enumerate(fs):
        cut = int(starts[first + i * step])
        parts.append(sym[at:cut])
        parts.append(np.asarray(f[0], dtype=np.int32))
        at = cut
    parts.append(sym[at:end])
    return np.concatenate(parts)


# ---------------------------------------------------------------- exams

def curve(lp):
    """Mean bits per word over the second half of the stream up to each checkpoint."""
    out = {}
    for c in CHECKPOINTS:
        n = c if c <= len(lp) else (len(lp) if c <= 1.01 * len(lp) + 1000 else 0)
        if n:
            out[c] = float(-lp[n // 2:n].mean())
    out["all"] = float(-lp[len(lp) // 2:].mean())
    return out


def blimp(model, stoi, half="dev", limit=None, names=None):
    """Accuracy per paradigm. A tie counts as wrong."""
    data = load_blimp(half)
    dot = stoi["."]
    res = {}
    for name, pairs in data.items():
        if names is not None and name not in names:
            continue
        ok = 0
        pairs = pairs[:limit] if limit else pairs
        for good, bad in pairs:
            g = model.score([dot] + encode(good, stoi)).sum()
            b = model.score([dot] + encode(bad, stoi)).sum()
            ok += g > b
        res[name] = ok / len(pairs)
    res["MEAN"] = float(np.mean(list(res.values())))
    return res


BIND = (
    # (worked example, question, which name is right: 0 = first, 1 = second)
    ("{a} gave {b} a {o} . {b} thanked {a} .", "{a} gave {b} a {o} . {b} thanked", 0),
    ("{a} called {b} . {a} waited for {b} .", "{a} called {b} . {a} waited for", 1),
    ("{a} chased {b} . {b} ran and {b} hid .", "{a} chased {b} . {b} ran and", 1),
    ("{a} found {b} . {a} smiled and {a} waved .", "{a} found {b} . {a} smiled and", 0),
)
OBJECTS = ("pen", "book", "ball", "cup", "toy")


def binding_items(stoi, n=1000, seed=0):
    """Two worked examples and a third to complete, all with made-up names.

    In two templates the right name is the most recent one, in two it is
    not; in two it is the first one introduced, in two the second. So
    "copy the most recent name" and "copy the first name" both score 50%.
    """
    rng = np.random.RandomState(seed)
    names = [probe_word(i) for i in range(2 * N_FACTS, N_PROBE_WORDS)]
    items = []
    for k in range(n):
        ex, q, right = BIND[k % 4]
        nm = rng.choice(names, 6, replace=False)
        ob = rng.choice(OBJECTS, 3, replace=False)
        text = ". " + ex.format(a=nm[0], b=nm[1], o=ob[0]) + " " + ex.format(a=nm[2], b=nm[3], o=ob[1]) \
            + " " + q.format(a=nm[4], b=nm[5], o=ob[2])
        items.append((encode(text.split(), stoi), stoi[nm[4 + right]], stoi[nm[5 - right]], k % 4))
    return items


def binding(model, stoi, n=1000):
    ok = np.zeros(4)
    cnt = np.zeros(4)
    for ctx, right, wrong, tpl in binding_items(stoi, n):
        r = model.score(ctx + [right])[-1]
        w = model.score(ctx + [wrong])[-1]
        ok[tpl] += r > w
        cnt[tpl] += 1
    return {"mean": float(ok.sum() / cnt.sum()), "by_template": [float(x) for x in ok / cnt]}


def told_once(model, stoi):
    ok = 0
    fs = facts(stoi)
    for sent, q, right, wrong in fs:
        r = model.score(q + [right])[-1]
        w = model.score(q + [wrong])[-1]
        ok += r > w
    return ok / len(fs)
