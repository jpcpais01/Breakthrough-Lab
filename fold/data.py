"""The text every contestant of the Fold test reads, and the split into
what may be counted and what is held out.

The words are the Stage A stream of the Rhyme test (rhyme/exam.py):
AO-CHILDES interleaved with the start of wikipedia1.txt, 10M words,
lowercased, punctuation split off. Here every word keeps its spelling:
`fsym` holds one id per distinct spelling, so a contestant may look at
the letters of a rare word.
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RHYME = os.path.join(os.path.dirname(HERE), "rhyme")
sys.path.insert(0, RHYME)
import common                                            # noqa: E402
from common import interleave, read_lines, tokenize      # noqa: E402

BIG = os.environ.get("FOLD_STREAM", "") == "big"     # the same first 10M words, then the rest of the Wikipedia sample (about 46M words in all)
DATA = os.path.join(HERE, "data_big" if BIG else "data")
TOTAL = 10_000_000
HELD_OUT = 200_000            # the last words of the stream: never counted, never trained on


def full_stream():
    """(fsym, starts, words): ids of every spelling, line starts, id -> spelling.

    Ids are in order of falling frequency, so id < n means "one of the n
    most frequent words". Cached in fold/data/.
    """
    os.makedirs(DATA, exist_ok=True)
    cache = os.path.join(DATA, "full.npz")
    vfile = os.path.join(DATA, "full_words.json")
    if os.path.exists(cache) and os.path.exists(vfile):
        z = np.load(cache)
        return z["fsym"], z["starts"], json.load(open(vfile))
    a, na = read_lines(os.path.join(common.DATA, "aochildes.txt"))
    b, nb = read_lines(os.path.join(common.DATA, "wikipedia1.txt"), max_words=TOTAL - na)
    lines = interleave(a, b)
    if BIG:
        rest, _ = read_lines(os.path.join(common.DATA, "wikipedia1.txt"))
        lines += rest[len(b):]
        for name in ("wikipedia2.txt", "wikipedia3.txt"):
            more, _ = read_lines(os.path.join(common.DATA, name))
            lines += more
    from collections import Counter
    c = Counter()
    for toks in lines:
        c.update(toks)
    words = [w for w, _ in c.most_common()]
    stoi = {w: i for i, w in enumerate(words)}
    total = sum(len(t) for t in lines)
    fsym = np.empty(total, dtype=np.int32)
    k = 0
    for toks in lines:
        for w in toks:
            fsym[k] = stoi[w]
            k += 1
    starts = np.zeros(len(lines) + 1, dtype=np.int64)
    np.cumsum([len(t) for t in lines], out=starts[1:])
    np.savez(cache, fsym=fsym, starts=starts)
    json.dump(words, open(vfile, "w"))
    return fsym, starts, words


def split(fsym, starts, n_words=None):
    """(train, held): the first n_words (cut at a line end) and the held-out tail.

    The held-out tail is always the same last lines of the full stream.
    """
    cut = int(starts[np.searchsorted(starts, len(fsym) - HELD_OUT)])
    held = fsym[cut:]
    if n_words is None or n_words >= cut:
        return fsym[:cut], held
    end = int(starts[np.searchsorted(starts, n_words, side="right") - 1])
    return fsym[:end], held


def blimp_pairs(half):
    """{paradigm: [(good words, bad words)]} as spelled tokens."""
    return common.load_blimp(half)


if __name__ == "__main__":
    fsym, starts, words = full_stream()
    tr, held = split(fsym, starts)
    print("words", len(fsym), "spellings", len(words), "train", len(tr), "held out", len(held))
    cnt = np.bincount(fsym)
    for n in (10_000, 30_000, 60_000, 100_000):
        print("  top %6d spellings cover %.4f of the words" % (n, cnt[:n].sum() / len(fsym)))
    print("  spellings seen once: %d, twice: %d" % ((cnt == 1).sum(), (cnt == 2).sum()))
