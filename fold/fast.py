"""Counting by sorting: the same counts as fold.py, made on a graphics card.

fold.py counts one word at a time into a hash table. Here every count of a level is made at
once: the keys of all its sightings are sorted, and equal keys lie side by side, so a count is
the length of a run. The Kneser-Ney rule ("a shorter context counts the different longer ones
it was seen in, not the sightings") becomes: the sightings of level n are the first sightings
of level n + 1. Sorting is what a graphics card does fastest, and the same code runs on a
processor when there is no card.

The tables come out sorted by key, with no empty slots. kn.find reads a sorted table through
a small index of where each leading bit pattern starts (see pack), so everything that scores
with the tables (fold.score and what it calls) is unchanged.

    python fast.py check 2000000 400        # same counts and same scores as fold.py?
    python fast.py run 30000000 400,200,300 # three counters on 30M words: seconds, bits, the exam
"""
import os
import sys
import time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D                                  # noqa: E402
import kn                                         # noqa: E402
import kinds as KD                                # noqa: E402
import kinds_fast as KF                           # noqa: E402
import chain as CH                                # noqa: E402
import fold as F                                  # noqa: E402
from numba import njit, prange                    # noqa: E402

ORDER = kn.ORDER
MASK64 = (1 << 64) - 1


def s64(x):
    """A 64-bit pattern as the signed number torch holds it in."""
    x &= MASK64
    return x - (1 << 64) if x >= (1 << 63) else x


M1 = s64(int(kn.M1))
M2 = s64(int(kn.M2))
M1x2 = s64(2 * int(kn.M1))
SIGN = -(1 << 63)                                 # key ^ SIGN sorts, as a signed number, in the order of the unsigned key
LOW31 = (1 << 31) - 1


def cores():
    """Processor cores this process may really use: a rented pod shows the whole machine's
    cores but is held to a share of them."""
    n = len(os.sched_getaffinity(0))
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            n = min(n, max(1, round(int(quota) / int(period))))
    except (OSError, ValueError):
        try:
            quota = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
            period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
            if quota > 0:
                n = min(n, max(1, round(quota / period)))
        except (OSError, ValueError):
            pass
    return n


def use_cores():
    """Tell numba and torch how many cores there are. Returns the number."""
    import numba
    n = min(cores(), numba.config.NUMBA_NUM_THREADS)
    numba.set_num_threads(n)
    torch.set_num_threads(n)
    return n


def device():
    want = os.environ.get("FAST_DEVICE", "auto")
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


# ---------------------------------------------------------------- keys (the hashes of kn.py and chain.py, a whole level at once)

def step(h, item):
    h = (h ^ (item + M1)) * M2
    return h ^ ((h >> 33) & LOW31)                # the shift of an unsigned number


def fix0(h):
    return torch.where(h == 0, torch.ones_like(h), h)


def word_keys(sym, pos, n):
    """kn.gram_key for the n words ending at each position."""
    h = torch.full_like(pos, s64(n * int(kn.M2)))
    for d in range(n - 1, -1, -1):
        h = step(h, sym[pos - d].long())
    return fix0(h)


def mix(ckey, k):
    """fold.mix: a context and the kind of the word after it."""
    return fix0(step(ckey, k))


def with_kind(ckey, k):
    """chain.with_kind"""
    h = (ckey ^ (k + M1x2)) * M2
    return fix0(h ^ ((h >> 33) & LOW31))


# ---------------------------------------------------------------- runs of equal keys

def runs(sk):
    """Start of every run of equal keys in a sorted list, and the length of each run."""
    new = torch.ones(len(sk), dtype=torch.bool, device=sk.device)
    new[1:] = sk[1:] != sk[:-1]
    idx = new.nonzero().squeeze(1)
    ends = torch.cat([idx[1:], torch.tensor([len(sk)], device=sk.device)])
    return idx, ends - idx


def group(sk, c):
    """Kneser-Ney statistics of every context: sk = context key of each gram (not sorted),
    c = the gram's count. Returns the contexts in key order with the total of their counts
    and how many of their grams have count 1, 2, and 3 or more."""
    sk, perm = torch.sort(sk)
    c = c[perm]
    del perm
    idx, _ = runs(sk)
    ends = torch.cat([idx[1:], torch.tensor([len(sk)], device=sk.device)]) - 1
    out = [sk[idx]]
    zero = torch.zeros(1, dtype=torch.int64, device=sk.device)
    for v in (c, c == 1, c == 2, c >= 3):
        cs = torch.cumsum(v.long(), 0)[ends]
        out.append(torch.diff(cs, prepend=zero).int())
    return out


def level(g, ev):
    """One level: g = key of each sighting (sightings in text order). Returns the different
    keys in order, the count of each, and the place of its first sighting."""
    gs, perm = torch.sort(g, stable=True)
    idx, cnt = runs(gs)
    return gs[idx], cnt, ev[perm[idx]]


def count_of_counts(nk, n, cnt):
    for c in range(1, 5):
        nk[n, c] = int((cnt == c).sum())


def empty_context(nk, cnt):
    nk[0, 0] = int(cnt.sum())
    nk[0, 1] = int((cnt == 1).sum())
    nk[0, 2] = int((cnt == 2).sum())
    nk[0, 3] = int((cnt >= 3).sum())


# ---------------------------------------------------------------- tables that kn.find can read

class Table:
    """keys[0] = 0 (where a key that is not there lands), then the keys in order, then the
    index: where each pattern of the leading `b` bits starts, then the number of keys and b."""

    def fill(self):
        return 1.0

    def t(self):
        return (self.keys, self.cnt, self.tot, self.n1, self.n2, self.n3, self.nk)


def pack(sk, fields):
    """sk: the keys in order (as key ^ SIGN). fields: arrays that go with them. Returns the key
    array kn.find reads and the fields, each with a zero in front (slot 0 = not there)."""
    ne = len(sk)
    b = max(1, int(np.ceil(np.log2(max(ne, 2)))) - 3)
    bucket = (sk >> (64 - b)) + (1 << (b - 1))
    starts = torch.zeros((1 << b) + 1, dtype=torch.int64, device=sk.device)
    starts[1:] = torch.cumsum(torch.bincount(bucket, minlength=1 << b), 0)
    starts += 1
    L = ne + 1 + len(starts) + 2
    pad = 1 if L & (L - 1) == 0 else 0             # a length that is a power of two means a hash table to kn.find
    keys = np.zeros(L + pad, dtype=np.uint64)
    keys[1:ne + 1] = (sk ^ SIGN).cpu().numpy().view(np.uint64)
    keys[ne + 1:ne + 1 + len(starts)] = starts.cpu().numpy().view(np.uint64)
    keys[-2] = ne
    keys[-1] = b
    out = []
    for f in fields:
        a = np.zeros(ne + 1, dtype=np.int32)
        a[1:] = f.cpu().numpy()
        out.append(a)
    return keys, out


def merge(blocks, width):
    """blocks: (keys in order, field, field, ...) lists; a missing field is None (zeros).
    Returns all keys in order and the fields beside them."""
    dev = blocks[0][0].device
    sk, perm = torch.sort(torch.cat([b[0] for b in blocks]))
    fields = []
    for j in range(1, width + 1):
        f = torch.cat([b[j] if b[j] is not None else torch.zeros(len(b[0]), dtype=torch.int32, device=dev) for b in blocks])
        fields.append(f[perm])
    return sk, fields


# ---------------------------------------------------------------- exact words

class Words:
    """The exact-word table of fold.count_words, which does not depend on the kinds, and what
    is needed to add any counter's sums over the words of a kind afterwards (sums)."""

    def __init__(self, sym):
        dev = sym.device
        N = len(sym)
        nk = np.zeros((ORDER + 1, 6), dtype=np.int64)
        blocks = []
        self.levels = []                           # per order above 1: context key, last word and count of every gram
        ev = torch.arange(ORDER - 1, N, device=dev)
        pend = None
        for n in range(ORDER, 0, -1):
            keys, cnt, first = level(word_keys(sym, ev, n) ^ SIGN, ev)
            del ev
            count_of_counts(nk, n, cnt)
            stats = [None] * 4
            if pend is not None:                   # this level's grams are the contexts of the level above
                at = torch.searchsorted(keys, pend[0])
                stats = []
                for v in pend[1:]:
                    f = torch.zeros(len(keys), dtype=torch.int32, device=dev)
                    f[at] = v
                    stats.append(f)
            blocks.append((keys, cnt.int(), *stats))
            last = sym[first]
            if n > 1:
                ck = word_keys(sym, first - 1, n - 1)
                pend = group(ck ^ SIGN, cnt)
                self.levels.append((ck, last, cnt.int()))
                mask = torch.zeros(N, dtype=torch.bool, device=dev)
                mask[first] = True
                mask[n - 2] = True                 # the text starts here: the first n - 1 words are counted once as they are
                ev = mask.nonzero().squeeze(1)
                del mask
            else:
                empty_context(nk, cnt)
                self.single = (last, cnt)
            del first, cnt, keys
        sk, fields = merge(blocks, 5)
        del blocks
        self.W = Table()
        self.W.keys, (self.W.cnt, self.W.tot, self.W.n1, self.W.n2, self.W.n3) = pack(sk, fields)
        self.W.nk = nk

    def sums(self, kind):
        """kind: the kind of every spelling, on the device. Returns (gkeys, gsum, g1, g2, g3, usum)."""
        C = int(kind.max()) + 1
        blocks = [group(mix(ck, kind[last.long()].long()) ^ SIGN, cnt) for ck, last, cnt in self.levels]
        sk, fields = merge(blocks, 4)
        del blocks
        gkeys, (gsum, g1, g2, g3) = pack(sk, fields)
        last, cnt = self.single
        k = kind[last.long()].long()
        usum = np.zeros((C, 4), dtype=np.int64)
        for col, v in enumerate((cnt, cnt == 1, cnt == 2, cnt >= 3)):
            usum[:, col] = torch.bincount(k, weights=v.double(), minlength=C).cpu().numpy().astype(np.int64)
        return gkeys, gsum, g1, g2, g3, usum


def count_words(sym, kinds):
    """sym: the text as word ids, on the device. kinds: one list of kinds (kind of every
    spelling, on the device) per counter. Returns W (a Table), and for each counter
    (gkeys, gsum, g1, g2, g3, usum)."""
    w = Words(sym)
    return w.W, [w.sums(k) for k in kinds]


# ---------------------------------------------------------------- kinds after kinds

def count_kinds(ks, is_end, none, levels=4, salt=0):
    """The table of fold.count_kinds for the plain reading (fold.PLAIN): which kind follows
    the last `levels` kinds, blurred by dropping the farthest, back to the sentence end.

    ks: the kind of every word of the text, on the device. is_end[k]: kind k ends a sentence.
    """
    dev = ks.device
    N = len(ks)
    pos = torch.arange(N, device=dev)
    e = torch.where(is_end[ks], pos, torch.full_like(pos, -1))
    floor = torch.empty_like(pos)                  # the farthest word in sight: the last sentence end before each word
    floor[0] = 0
    floor[1:] = torch.cummax(e, 0)[0][:-1].clamp(min=0)
    del e
    ksl = ks.long()

    def view(lev, at):
        h = torch.full_like(at, s64((lev + 1 + salt) * int(kn.M2)))
        if lev == 0:
            return h
        lo = floor[at]
        for j in range(lev, 0, -1):
            p = at - j
            item = torch.where(p >= lo, ksl[p.clamp(min=0)], torch.full_like(at, none))
            h = step(h, item)
        return fix0(h)

    L = levels + 1
    nk = np.zeros((L + 1, 6), dtype=np.int64)
    blocks = []
    ev = pos
    for lev in range(levels, -1, -1):
        ck = view(lev, ev)
        keys, cnt, first = level(with_kind(ck, ksl[ev]) ^ SIGN, ev)
        del ck, ev
        count_of_counts(nk, lev + 1, cnt)
        blocks.append((keys, cnt.int(), None, None, None, None))
        if lev > 0:
            ckeys, tot, a1, a2, a3 = group(view(lev, first) ^ SIGN, cnt)
            blocks.append((ckeys, None, tot, a1, a2, a3))
            mask = torch.zeros(N, dtype=torch.bool, device=dev)
            mask[first] = True
            ev = mask.nonzero().squeeze(1)
            del mask
        else:
            empty_context(nk, cnt)
    sk, fields = merge(blocks, 5)
    T = Table()
    T.keys, (T.cnt, T.tot, T.n1, T.n2, T.n3) = pack(sk, fields)
    T.nk = nk
    return T


# ---------------------------------------------------------------- a counter that scores like fold.Fold

def counter(words, counts, kind, W, g, K, is_end, end=None):
    """A fold.Fold (kinds only) around tables made here: it scores as fold.py scores.
    end: the endings rule that came with the kinds (kinds_fast), for words the text never showed."""
    m = object.__new__(F.Fold)
    m.log = print
    m.words = list(words)
    m.wid = {w: i for i, w in enumerate(m.words)}
    m.counts = counts.astype(np.float64)
    m.kind = kind.astype(np.int32)
    m.C = int(kind.max()) + 1
    if end is None or end.C != m.C:
        known = np.nonzero(m.counts >= 10)[0]
        end = KD.Endings([words[i] for i in known], kind[known], m.counts[known], m.C)
    m.endings = end
    m.NI = 2 * m.C
    m.none = m.NI
    m.gmap = np.zeros((3, m.NI + 1), dtype=np.int32)       # the plain reading uses the kinds themselves, no coarse grains
    m.gmap[0] = np.arange(m.NI + 1)
    m.is_end = is_end
    m.T = np.full((m.NI, m.NI), -1, dtype=np.int32)
    m.Ts = None
    m.can = None
    m.W = W
    m.gkeys, m.gsum, m.g1, m.g2, m.g3, m.usum = g
    m.V = len(words)
    m.tshare = np.bincount(m.kind, minlength=m.C) / float(m.V)
    m.mode = 5
    m.words_say = 0.0
    m.loud = 1.0
    m.off, m.gran, m.lens, m.full, m.nlev = CH.stack_specs(F.PLAIN)
    m.K = K
    m.knk = K.nk[None].copy()
    m.lam = np.full(1, 1.0)
    return m


def ends(kind, words, C):
    is_end = np.zeros(2 * C + 1, dtype=np.bool_)
    wid = {w: i for i, w in enumerate(words)}
    for w in (".", "?", "!"):
        is_end[kind[wid[w]]] = True
    return is_end


@njit(parallel=True, cache=True)
def score_spans(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum,
                keys, cnt, tot, n1, n2, n3, nk, X, off, gran, lens, nlev, gmap, lam,
                sym, ks, V, tshare, C, spans, out, mode, wv, loud):
    """fold.score for many stretches of one text at once, on all cores: span = (first word
    that may be used as context, first word scored, end)."""
    for s in prange(spans.shape[0]):
        lo = spans[s, 0]
        a = spans[s, 1]
        b = spans[s, 2]
        parts = np.empty((b - a, 2))
        F.score(wk, wc, wt, w1, w2, w3, wnk, gkeys, gsum, g1, g2, g3, usum,
                keys, cnt, tot, n1, n2, n3, nk, X, off, gran, lens, nlev, gmap, lam,
                sym, ks, V, tshare, C, a, b, lo, out[a:b], parts, mode, wv, loud)


def score_all(m, sym, spans):
    """log2 P of every word inside the spans (zero elsewhere)."""
    sym = np.asarray(sym, dtype=np.int32)
    ks = m.kind[sym].astype(np.int32)
    out = np.zeros(len(sym))
    score_spans(*m.W.t(), *m.G(), *m.KT(), m.stack(ks), *m.VW(), m.lam,
                sym, ks, m.V, m.tshare, m.C, spans, out, m.mode, m.words_say, m.loud)
    return out


def held_spans(n, chunk=50_000):
    """The stretches of fold.held_bits: each word with up to 64 words before its stretch as context."""
    return np.array([(max(0, s - 64), s + 1, min(s + chunk + 1, n)) for s in range(0, n - 1, chunk)], dtype=np.int64)


def exam_text(half):
    """Every sentence of the exam after a full stop, as one text, with a span for each."""
    toks, spans, sizes, names = [], [], [], []
    for name, pairs in D.blimp_pairs(half).items():
        names.append(name)
        sizes.append(len(pairs))
        for good, bad in pairs:
            for sent in (good, bad):
                a = len(toks)
                toks.append(".")
                toks.extend(sent)
                spans.append((a, a + 1, len(toks)))
    return names, sizes, toks, np.array(spans, dtype=np.int64)


def exam_score(lp, spans, names, sizes):
    """Share of pairs where the good sentence is more probable (ties are wrong), per paradigm."""
    tot = np.add.reduceat(lp, spans[:, 0])
    ok = tot[0::2] > tot[1::2]
    res = {}
    at = 0
    for name, n in zip(names, sizes):
        res[name] = float(ok[at:at + n].mean())
        at += n
    res["MEAN"] = float(np.mean([res[x] for x in names]))
    return res


def mixture(lps):
    return np.log2(np.exp2(np.array(lps)).mean(0))


def run(words_n, Cs, tag, half="dev"):
    """Three counters (or as many as Cs names) on the first words_n words: the seconds it takes
    to make them, the bits per word of the held-out text and the exam, each alone and together.
    Each counter is scored as soon as it is made and then dropped, so the memory holds the
    shared exact-word table and one counter. The clock stops while a counter is scored."""
    import json
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts, words_n)
    n = len(train)
    dev = device()
    torch.zeros(1, device=dev)
    threads = use_cores()
    log = lambda *a: print(*a, flush=True)        # noqa: E731
    log("%d words, counters with %s kinds, on %s and %d cores" % (n, Cs, torch.cuda.get_device_name(0) if dev.type == "cuda" else "the processor", threads))
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    hs = held_spans(len(held))
    if half != "none":
        names, sizes, toks, spans = exam_text(half)
    t0 = time.time()
    sym = torch.from_numpy(train.astype(np.int32)).to(dev)
    counts = np.bincount(train, minlength=len(words))
    w = Words(sym)
    sync()
    t_words = time.time() - t0
    log("  exact words counted, %.1f s" % t_words)
    seed = int(os.environ.get("FAST_SEED", "0"))             # the first guess of the sorting into kinds
    co = KF.Company(sym, counts, words, seed=seed)
    sync()
    t_company = time.time() - t0 - t_words
    log("  who stands next to whom, %.1f s" % t_company)
    seconds = time.time() - t0
    kinfo, t_kinds, t_tables, keys, hl, el = {}, [], [], {"words": int(w.W.keys[-2]), "sums": [], "kinds": []}, [], []
    for C in Cs:
        t1 = time.time()
        kind, end, kinfo[str(C)] = co.learn(C, threads, log=lambda *a: None)
        t2 = time.time()
        tk = torch.from_numpy(kind.astype(np.int32)).to(dev)
        is_end = ends(kind, words, int(kind.max()) + 1)
        g = w.sums(tk)
        K = count_kinds(tk[sym.long()], torch.from_numpy(is_end).to(dev), 2 * (int(kind.max()) + 1))
        m = counter(words, counts, kind, w.W, g, K, is_end, end)
        del tk
        sync()
        t3 = time.time()
        seconds += t3 - t1
        t_kinds.append(t2 - t1)
        t_tables.append(t3 - t2)
        keys["sums"].append(int(m.gkeys[-2]))
        keys["kinds"].append(int(m.K.keys[-2]))
        np.save(os.path.join(D.DATA, "kinds_fast_%d_%d.npy" % (n, C)), kind)
        hl.append(score_all(m, held, hs)[1:])
        if half != "none":
            el.append(score_all(m, m.ids(toks), spans))
        log("  %d kinds: sorted in %.1f s (%.4f bits of company, %d sweeps), counted in %.1f s | alone %.4f bits per word%s" % (
            C, t2 - t1, kinfo[str(C)]["sweeps"][-1]["bits"], len(kinfo[str(C)]["sweeps"]), t3 - t2, -hl[-1].mean(),
            ", exam %.4f" % exam_score(el[-1], spans, names, sizes)["MEAN"] if half != "none" else ""))
        del m, g, K
    peak = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0
    log("  all counted: %.1f s by the clock (the clock stops while a counter is scored)" % seconds)
    res = {"tag": tag, "words": n, "counters": Cs, "device": str(dev), "cores": threads, "seed": seed, "seconds": seconds,
           "seconds_words": t_words, "seconds_company": t_company, "seconds_kinds": t_kinds, "seconds_tables": t_tables,
           "card_gb": peak, "kinds": kinfo, "table_keys": keys}
    res["bits"] = {str(C): float(-h.mean()) for C, h in zip(Cs, hl)}
    res["bits_together"] = [float(-mixture(hl[:k]).mean()) for k in range(1, len(Cs) + 1)]
    log("  held-out text: %s bits per word alone, %.4f together" % (" ".join("%.4f" % res["bits"][str(C)] for C in Cs), res["bits_together"][-1]))
    if half != "none":
        res["exam"] = {str(C): exam_score(e, spans, names, sizes) for C, e in zip(Cs, el)}
        res["exam_together"] = [exam_score(mixture(el[:k]), spans, names, sizes) for k in range(1, len(Cs) + 1)]
        log("  exam, %s half: %s alone, %.4f together" % (
            "open" if half == "dev" else half, " ".join("%.4f" % res["exam"][str(C)]["MEAN"] for C in Cs), res["exam_together"][-1]["MEAN"]))
    json.dump(res, open(os.path.join(HERE, "runs", "fast_%s.json" % tag), "w"), indent=1)
    return res


# ---------------------------------------------------------------- check against fold.py

def same_table(name, old_keys, old_fields, new_keys, new_fields):
    """Every key of the hash table, with what stands beside it, is in the sorted table and
    the other way round."""
    live = np.nonzero(old_keys)[0]
    ne = int(new_keys[-2])
    order = np.argsort(old_keys[live])
    ok = len(live) == ne and np.array_equal(old_keys[live][order], new_keys[1:ne + 1])
    for fo, fn in zip(old_fields, new_fields):
        ok = ok and np.array_equal(fo[live][order], fn[1:ne + 1])
    print("  %-22s %s (%d keys before, %d now)" % (name, "the same" if ok else "DIFFERENT", len(live), ne), flush=True)
    return ok


def check(words_n, C):
    import fold as F
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts, words_n)
    t0 = time.time()
    old = F.Fold(train, words, C=C, rules=None, log=lambda *a: None)
    print("fold.py: %d words, %d kinds, %.1f s" % (len(train), old.C, time.time() - t0), flush=True)
    dev = device()
    t0 = time.time()
    sym = torch.from_numpy(train.astype(np.int32)).to(dev)
    kind = torch.from_numpy(old.kind[:len(words)].astype(np.int32)).to(dev)
    W, G = count_words(sym, [kind])
    t1 = time.time()
    K = count_kinds(kind[sym.long()], torch.from_numpy(old.is_end).to(dev), old.none)
    t2 = time.time()
    print("fast.py on %s: words %.1f s, kinds %.1f s" % (dev, t1 - t0, t2 - t1), flush=True)
    ok = same_table("exact words", old.W.keys, (old.W.cnt, old.W.tot, old.W.n1, old.W.n2, old.W.n3),
                    W.keys, (W.cnt, W.tot, W.n1, W.n2, W.n3))
    ok &= bool(np.array_equal(old.W.nk, W.nk))
    print("  counts of counts       %s" % ("the same" if np.array_equal(old.W.nk, W.nk) else "DIFFERENT"))
    g = G[0]
    ok &= same_table("sums over a kind", old.gkeys, (old.gsum, old.g1, old.g2, old.g3), g[0], g[1:5])
    ok &= bool(np.array_equal(old.usum, g[5]))
    print("  sums, no context       %s" % ("the same" if np.array_equal(old.usum, g[5]) else "DIFFERENT"))
    ok &= same_table("kinds after kinds", old.K.keys, (old.K.cnt, old.K.tot, old.K.n1, old.K.n2, old.K.n3),
                     K.keys, (K.cnt, K.tot, K.n1, K.n2, K.n3))
    ok &= bool(np.array_equal(old.knk[0], K.nk))
    print("  their counts of counts %s" % ("the same" if np.array_equal(old.knk[0], K.nk) else "DIFFERENT"))
    # the same scores, read through the sorted tables
    seg = held[:200_000]
    a = old.score_ids(seg)
    old.W = W
    old.gkeys, old.gsum, old.g1, old.g2, old.g3, old.usum = g
    old.K = K
    old.knk = K.nk[None]
    t0 = time.time()
    b = old.score_ids(seg)
    same = np.array_equal(a, b)
    print("  scores of %d held-out words: %s (%.4f bits per word, %.1f s through the sorted tables)" % (
        len(a), "the same to the last bit" if same else "DIFFERENT, largest gap %.3g" % np.abs(a - b).max(), -a.mean(), time.time() - t0))
    print("ALL THE SAME" if ok and same else "NOT THE SAME")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 400)
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")], sys.argv[4] if len(sys.argv) > 4 else "run",
            sys.argv[5] if len(sys.argv) > 5 else "dev")
