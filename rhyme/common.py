"""Shared text handling for the Rhyme race: tokens, vocabulary, the stream.

Every contestant sees exactly the same integer stream, so differences in
results cannot come from tokenisation.
"""
import os
import re
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

VOCAB_WORDS = 30000          # most frequent words of the stream
N_PROBE_WORDS = 400          # reserved made-up words, never in the corpus
UNK = 0                      # id of <unk>

_tok = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)*|[^\sa-z0-9]")


def tokenize(line):
    """Lowercase, split punctuation off, keep apostrophes inside words."""
    return _tok.findall(line.lower())


def probe_word(i):
    return "zq%03dx" % i


def read_lines(path, max_words=None):
    out, n = [], 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = tokenize(line)
            if not toks:
                continue
            out.append(toks)
            n += len(toks)
            if max_words is not None and n >= max_words:
                break
    return out, n


def interleave(a, b, chunks=200, seed=0):
    """Mix two lists of lines in blocks so the stream is roughly stationary.

    The seed only changes the order of the blocks inside each source's own
    sequence of blocks; each source stays in its original order.
    """
    rng = np.random.RandomState(seed)
    ca = np.array_split(np.arange(len(a)), chunks)
    cb = np.array_split(np.arange(len(b)), chunks)
    out = []
    for i in range(chunks):
        pair = [(a, ca[i]), (b, cb[i])]
        if rng.rand() < 0.5:
            pair.reverse()
        for src, idx in pair:
            for k in idx:
                out.append(src[k])
    return out


def build_vocab(lines):
    from collections import Counter
    c = Counter()
    for toks in lines:
        c.update(toks)
    words = [w for w, _ in c.most_common(VOCAB_WORDS)]
    itos = ["<unk>"] + words + [probe_word(i) for i in range(N_PROBE_WORDS)]
    stoi = {w: i for i, w in enumerate(itos)}
    return itos, stoi


def encode(toks, stoi):
    return [stoi.get(w, UNK) for w in toks]


def encode_lines(lines, stoi):
    total = sum(len(t) for t in lines)
    arr = np.empty(total, dtype=np.int32)
    k = 0
    for toks in lines:
        for w in toks:
            arr[k] = stoi.get(w, UNK)
            k += 1
    return arr


def load_blimp(half):
    """half = 'dev' (pairs 0..499) or 'test' (pairs 500..999)."""
    names = [l.strip() for l in open(os.path.join(DATA, "blimp_names.txt")) if l.strip()]
    out = {}
    for n in names:
        pairs = []
        with open(os.path.join(DATA, "blimp", n + ".jsonl")) as f:
            for i, line in enumerate(f):
                if (half == "dev") != (i < 500):
                    continue
                d = json.loads(line)
                pairs.append((tokenize(d["sentence_good"]), tokenize(d["sentence_bad"])))
        out[n] = pairs
    return out
