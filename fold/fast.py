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

def count_words(sym, kinds, log=None):
    """The tables of fold.count_words.

    sym: the text as word ids, on the device. kinds: one list of kinds (kind of every
    spelling, on the device) per counter. The exact-word table does not depend on the kinds
    and is made once; each counter gets its own sums over the words of a kind.
    Returns W (a Table), and for each counter (gkeys, gsum, g1, g2, g3, usum).
    """
    dev = sym.device
    N = len(sym)
    nk = np.zeros((ORDER + 1, 6), dtype=np.int64)
    blocks = []
    G = [[] for _ in kinds]
    usum = [np.zeros((int(k.max()) + 1, 4), dtype=np.int64) for k in kinds]
    ev = torch.arange(ORDER - 1, N, device=dev)
    pend = None
    for n in range(ORDER, 0, -1):
        keys, cnt, first = level(word_keys(sym, ev, n) ^ SIGN, ev)
        del ev
        count_of_counts(nk, n, cnt)
        stats = [None] * 4
        if pend is not None:                       # this level's grams are the contexts of the level above
            at = torch.searchsorted(keys, pend[0])
            stats = []
            for v in pend[1:]:
                f = torch.zeros(len(keys), dtype=torch.int32, device=dev)
                f[at] = v
                stats.append(f)
        blocks.append((keys, cnt.int(), *stats))
        if n > 1:
            ck = word_keys(sym, first - 1, n - 1)
            pend = group(ck ^ SIGN, cnt)
            last = sym[first].long()
            for j, kind in enumerate(kinds):
                G[j].append(group(mix(ck, kind[last].long()) ^ SIGN, cnt))
            del ck
            mask = torch.zeros(N, dtype=torch.bool, device=dev)
            mask[first] = True
            mask[n - 2] = True                     # the text starts here: the first n - 1 words are counted once as they are
            ev = mask.nonzero().squeeze(1)
            del mask
        else:
            empty_context(nk, cnt)
            last = sym[first].long()
            for j, kind in enumerate(kinds):
                k = kind[last].long()
                C = usum[j].shape[0]
                for col, v in enumerate((cnt, cnt == 1, cnt == 2, cnt >= 3)):
                    usum[j][:, col] = torch.bincount(k, weights=v.double(), minlength=C).cpu().numpy().astype(np.int64)
        del first, cnt, keys
    sk, fields = merge(blocks, 5)
    del blocks
    W = Table()
    W.keys, (W.cnt, W.tot, W.n1, W.n2, W.n3) = pack(sk, fields)
    W.nk = nk
    out = []
    for j in range(len(kinds)):
        sk, fields = merge(G[j], 4)
        G[j] = None
        gkeys, (gsum, g1, g2, g3) = pack(sk, fields)
        out.append((gkeys, gsum, g1, g2, g3, usum[j]))
    return W, out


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
