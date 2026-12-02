"""Text for the race, as raw UTF-8 bytes of Wikipedia (dump 20231101).

Bytes, with no cleaning, because that is the unit and the source of the
closest paper (arXiv 2610.05879), so the curves can be laid side by side.

Layout under the data folder:
  train/<lang>.npy        bytes of one training language
  fi_S.npy                the stream the learners read (2^20 bytes)
  fi_V.npy, fi_T.npy      validation and test windows, from later articles
  preq/<lang>.npy         [4, 2^20] streams for read-once curves
  meta.json
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DUMP = "20231101"
TEST = "fi"
DEV = ["et", "hu"]                  # same family as the test language, never trained on
REF = ["zh", "ja", "ko"]            # languages of the closest paper that we also never train on
# Kept out of training entirely: the whole Uralic family, and Chinese, Japanese,
# Korean with their relatives. Bot-written wikis (ceb, war, ce, arz, vo) are left out too.
TRAIN = """
en de nl sv da no nn is af fy lb fo nds
fr es it pt ro ca gl oc la eo ast an scn io ia
ru uk pl cs sk bg sr hr sl mk be bs sh
lt lv cy ga br gd el hy sq ka
tr az kk uz tt ky ba cv ug
ar he mt fa ku tg ps ckb sd
hi bn mr ta te ml kn gu pa ne si ur or as sa
vi id ms th tl jv su my km lo
eu sw yo ha ig so mg ht qu mn am zu bo
""".split()

STREAM = 1 << 20
SEG = 1024
N_VAL, N_TEST, N_PREQ = 48, 100, 4


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def articles(lang):
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", f"{DUMP}.{lang}", split="train", streaming=True)
    for ex in ds:
        t = ex["text"]
        if len(t) >= 500:
            yield t.encode("utf-8") + b"\n\n"


def take(it, n):
    """Whole articles until at least n bytes, cut to exactly n. None if the text runs out."""
    out, got = [], 0
    for a in it:
        out.append(a)
        got += len(a)
        if got >= n:
            return np.frombuffer(b"".join(out)[:n], dtype=np.uint8).copy()
    return None


def retry(fn, what, tries=4):
    for t in range(tries):
        try:
            return fn()
        except Exception as e:  # network or rate limit: wait and try again
            log(f"  {what}: {type(e).__name__}: {str(e)[:120]} (try {t + 1}/{tries})")
            time.sleep(20 * (t + 1))
    return None


def get_train(lang, d, cap, minimum):
    p = f"{d}/train/{lang}.npy"
    if os.path.exists(p):
        return lang, int(np.load(p, mmap_mode="r").shape[0])

    def go():
        out, got = [], 0
        for a in articles(lang):
            out.append(a)
            got += len(a)
            if got >= cap:
                break
        return np.frombuffer(b"".join(out)[:cap], dtype=np.uint8).copy()

    x = retry(go, lang)
    if x is None or len(x) < minimum:
        log(f"  skip {lang}: {'failed' if x is None else str(len(x)) + ' bytes, too small'}")
        return lang, 0
    np.save(p + ".tmp.npy", x)
    os.replace(p + ".tmp.npy", p)
    return lang, len(x)


def get_streams(lang, d, with_race_split):
    p = f"{d}/preq/{lang}.npy"
    if os.path.exists(p):
        return True

    def go():
        it = articles(lang)
        parts = {}
        if with_race_split:
            parts["S"] = take(it, STREAM)
            parts["V"] = take(it, N_VAL * SEG)
            parts["T"] = take(it, N_TEST * SEG)
        pre = [take(it, STREAM) for _ in range(N_PREQ)]
        if any(v is None for v in list(parts.values()) + pre):
            raise RuntimeError("not enough text")
        return parts, np.stack(pre)

    r = retry(go, lang)
    if r is None:
        return False
    parts, pre = r
    for k, v in parts.items():
        np.save(f"{d}/{lang}_{k}.npy", v)
    np.save(p + ".tmp.npy", pre)
    os.replace(p + ".tmp.npy", p)
    return True


def fake_language(rng, n):
    """A random order-2 Markov source over a random byte alphabet (smoke tests only)."""
    a = int(rng.integers(12, 40))
    alpha = rng.choice(256, a, replace=False).astype(np.uint8)
    probs = rng.dirichlet(np.full(a, 0.08), size=(a, a))
    cum = probs.cumsum(-1)
    u = rng.random(n)
    x = np.zeros(n, dtype=np.int64)
    p2 = p1 = 0
    for i in range(n):
        c = int(np.searchsorted(cum[p2, p1], u[i]))
        c = min(c, a - 1)
        x[i] = c
        p2, p1 = p1, c
    return alpha[x]


def prepare_fake(d, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(f"{d}/train", exist_ok=True)
    os.makedirs(f"{d}/preq", exist_ok=True)
    sizes = {}
    for i in range(40):
        x = fake_language(rng, 30000)
        np.save(f"{d}/train/l{i}.npy", x)
        sizes[f"l{i}"] = len(x)
    stream = 16384
    for lang in [TEST] + DEV + REF:
        x = fake_language(rng, stream * 3 + (N_VAL + N_TEST) * 64)
        if lang == TEST:
            np.save(f"{d}/{lang}_S.npy", x[:stream])
            np.save(f"{d}/{lang}_V.npy", x[stream:stream + N_VAL * 64])
            np.save(f"{d}/{lang}_T.npy", x[stream + N_VAL * 64:stream + (N_VAL + N_TEST) * 64])
        np.save(f"{d}/preq/{lang}.npy", x[-2 * stream:].reshape(2, stream))
    json.dump({"train": sizes, "fake": True}, open(f"{d}/meta.json", "w"))


def prepare(d, cap=16 << 20, minimum=3 << 20, workers=6):
    if os.path.exists(f"{d}/meta.json"):
        return json.load(open(f"{d}/meta.json"))
    os.makedirs(f"{d}/train", exist_ok=True)
    os.makedirs(f"{d}/preq", exist_ok=True)
    log(f"data: test language {TEST} first")
    if not get_streams(TEST, d, True):
        sys.exit("could not fetch the test language; nothing can run without it")
    for lang in DEV + REF:
        ok = get_streams(lang, d, False)
        log(f"data: reference language {lang} {'ok' if ok else 'FAILED (will be left out)'}")
    log(f"data: {len(TRAIN)} training languages, up to {cap >> 20} MB each")
    sizes = {}
    with ThreadPoolExecutor(workers) as ex:
        for lang, n in ex.map(lambda l: get_train(l, d, cap, minimum), TRAIN):
            if n:
                sizes[lang] = n
                log(f"  {lang}: {n / 1e6:.1f} MB ({len(sizes)} languages so far)")
    if len(sizes) < 40:
        sys.exit(f"only {len(sizes)} training languages arrived; the race needs many. Run again to retry.")
    meta = {"train": sizes, "fake": False, "dump": DUMP, "test": TEST, "dev": DEV, "ref": REF}
    json.dump(meta, open(f"{d}/meta.json", "w"))
    log(f"data: done, {len(sizes)} training languages, {sum(sizes.values()) / 1e6:.0f} MB")
    return meta


if __name__ == "__main__":
    prepare(sys.argv[1])
