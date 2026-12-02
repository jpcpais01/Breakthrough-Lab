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

STREAM = os.environ.get("FOLD_STREAM", "")
BIG = STREAM == "big"     # the same first 10M words, then the rest of the Wikipedia sample (44.6M words in all)
POD = STREAM == "pod"     # the big stream, then English Wikipedia from the open internet (see pod_stream)
POD_WORDS = int(os.environ.get("FOLD_POD_WORDS", "100000000"))      # words to count on in the pod stream
DATA = os.path.join(HERE, {"big": "data_big", "pod": "data_pod%d" % (POD_WORDS // 1_000_000)}.get(STREAM, "data"))
WIKI = ("wikimedia/wikipedia", "20231101.en")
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
    if POD:
        fsym, starts, words = pod_stream()
        np.savez(cache + ".part.npz", fsym=fsym, starts=starts)
        json.dump(words, open(vfile, "w"))
        os.replace(cache + ".part.npz", cache)
        return fsym, starts, words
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


_SENT = None


def wiki_sentences(text):
    """An article of the dump as sentences: lines that end like a sentence, cut after . ! ?

    Headings, lists and tables do not end like a sentence and are left out.
    """
    global _SENT
    if _SENT is None:
        import re
        _SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z\"'(\[])")
    for line in text.split("\n"):
        line = line.strip()
        if len(line) < 40 or line[-1] not in ".!?\"')":
            continue
        for sent in _SENT.split(line):
            toks = tokenize(sent)
            if len(toks) >= 3:
                yield toks


def wiki_articles(skip_files=1):
    """Texts of English Wikipedia articles, from the second file of the dump on.

    The first file holds the oldest articles, which the BabyBERTa sample that the stream
    already contains was drawn from; skipping it keeps the same text from being read twice.
    FOLD_WIKI_DIR = a folder of the dump's parquet files, when they are already on disk.
    """
    import glob
    import pyarrow.parquet as pq
    local = os.environ.get("FOLD_WIKI_DIR")
    if local:
        paths = sorted(glob.glob(os.path.join(local, "*.parquet")))
        get = lambda p: p
    else:
        from huggingface_hub import list_repo_files, hf_hub_download
        repo, sub = WIKI
        every = [f for f in list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")]
        paths = sorted(f for f in every if f.split("/")[0] == sub)
        if not paths:                                   # the dump was renamed: take the newest English one
            dirs = sorted({f.split("/")[0] for f in every if f.split("/")[0].endswith(".en")})
            assert dirs, "no English Wikipedia in %s" % repo
            paths = sorted(f for f in every if f.split("/")[0] == dirs[-1])
        paths = paths[skip_files:] if len(paths) > skip_files else paths
        get = lambda f: hf_hub_download(repo, f, repo_type="dataset", local_dir=os.path.join(DATA, "wiki"))
    assert paths, "no Wikipedia files found"
    for f in paths:
        path = get(f)
        print("  reading %s" % os.path.basename(path), flush=True)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["text"]):
            for text in batch.column(0).to_pylist():
                if text:
                    yield text


def pod_stream():
    """The big stream (the same 44.6M words, in the same order), then Wikipedia until POD_WORDS
    words can be counted and a held-out tail is left. Built word by word, so that the text is
    never held as Python lists; ids end in order of falling frequency as everywhere."""
    import subprocess
    import time
    from array import array
    t0 = time.time()
    bdir = os.path.join(HERE, "data_big")
    if not (os.path.exists(os.path.join(bdir, "full.npz")) and os.path.exists(os.path.join(bdir, "full_words.json"))):
        subprocess.run([sys.executable, os.path.abspath(__file__)], env=dict(os.environ, FOLD_STREAM="big"), check=True)
    z = np.load(os.path.join(bdir, "full.npz"))
    bsym, bstarts = z["fsym"], z["starts"]
    stoi = {w: i for i, w in enumerate(json.load(open(os.path.join(bdir, "full_words.json"))))}
    want = POD_WORDS + HELD_OUT + 1000
    extra, lens = array("i"), array("q")
    n = len(bsym)
    arts = 0
    if n < want:
        for text in wiki_articles():
            arts += 1
            for toks in wiki_sentences(text):
                for w in toks:
                    extra.append(stoi.setdefault(w, len(stoi)))
                lens.append(len(toks))
                n += len(toks)
            if n >= want:
                break
            if arts % 20000 == 0:
                print("  %d articles, %.1fM words, %.0f s" % (arts, n / 1e6, time.time() - t0), flush=True)
    prov = np.concatenate([bsym, np.frombuffer(extra, dtype=np.int32)]) if len(extra) else bsym
    counts = np.bincount(prov, minlength=len(stoi))
    order = np.argsort(-counts, kind="stable")
    rank = np.empty(len(stoi), dtype=np.int32)
    rank[order] = np.arange(len(stoi), dtype=np.int32)
    fsym = rank[prov]
    names = list(stoi)
    words = [names[i] for i in order]
    starts = np.concatenate([bstarts, bstarts[-1] + np.cumsum(np.frombuffer(lens, dtype=np.int64))]) if len(lens) else bstarts
    print("pod stream: %d words (%d from %d Wikipedia articles), %d spellings, %.0f s"
          % (len(fsym), len(extra), arts, len(words), time.time() - t0), flush=True)
    return fsym, starts.astype(np.int64), words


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
