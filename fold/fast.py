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


RANGE = 64_000_000                                  # entries sorted at a time when a table goes to the host


def merge_pack(blocks, width):
    """merge() and then pack(), a range of keys and one field on the device at a time: for
    tables that would not fit there twice. Every block's keys are in order, so a range of
    keys is a slice of each block. The same arrays."""
    dev = blocks[0][0].device
    ne = sum(len(b[0]) for b in blocks)
    bits = max(1, int(np.ceil(np.log2(max(ne, 2)))) - 3)
    ns = (1 << bits) + 1
    L = ne + 1 + ns + 2
    pad = 1 if L & (L - 1) == 0 else 0
    keys = np.zeros(L + pad, dtype=np.uint64)
    out = [np.zeros(ne + 1, dtype=np.int32) for _ in range(width)]
    ranges = 1 + ne // RANGE
    if ranges > 1 and not all(bool((b[0][1:] >= b[0][:-1]).all()) for b in blocks):
        ranges = 1
    edges = [-(1 << 63) + r * ((1 << 64) // ranges) for r in range(1, ranges)]
    cuts = [[0] + [int(torch.searchsorted(b[0], torch.tensor(e, dtype=torch.int64, device=dev))) for e in edges] + [len(b[0])] for b in blocks]
    hist = torch.zeros(1 << bits, dtype=torch.int64, device=dev)
    at = 1
    for r in range(ranges):
        part = [(b, c[r], c[r + 1]) for b, c in zip(blocks, cuts) if c[r + 1] > c[r]]
        if not part:
            continue
        sk, perm = torch.sort(torch.cat([b[0][lo:hi] for b, lo, hi in part]))
        m = len(sk)
        hist += torch.bincount((sk >> (64 - bits)) + (1 << (bits - 1)), minlength=1 << bits)
        keys[at:at + m] = (sk ^ SIGN).cpu().numpy().view(np.uint64)
        del sk
        for j in range(1, width + 1):
            f = torch.cat([b[j][lo:hi] if b[j] is not None else torch.zeros(hi - lo, dtype=torch.int32, device=dev) for b, lo, hi in part])[perm]
            out[j - 1][at:at + m] = f.cpu().numpy()
            del f
        del perm
        at += m
    starts = torch.zeros(ns, dtype=torch.int64, device=dev)
    starts[1:] = torch.cumsum(hist, 0)
    starts += 1
    keys[ne + 1:ne + 1 + ns] = starts.cpu().numpy().view(np.uint64)
    keys[-2] = ne
    keys[-1] = bits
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


# ---------------------------------------------------------------- more text than one sort can hold

def member(keys, want):
    """Which of `want` are in `keys` (a list in order, no key twice)."""
    if len(keys) == 0:
        return torch.zeros(len(want), dtype=torch.bool, device=want.device)
    i = torch.searchsorted(keys, want).clamp_(max=len(keys) - 1)
    return keys[i] == want


def places(mask, a, b):
    """The marked places of mask[a:b], as places of the whole text."""
    return mask[a:b].nonzero().squeeze(1) + a


def level_in_pieces(key_of, ev, piece):
    """level() for more sightings than one sort should hold: the sightings a piece at a time, in
    text order, and the pieces' results put together (the first sighting of a key is its first in
    the earliest piece, because the sort keeps equal keys in the order they came)."""
    if len(ev) <= piece:
        return level(key_of(ev), ev)
    keys = cnt = first = None
    for a in range(0, len(ev), piece):
        e = ev[a:a + piece]
        k, c, f = level(key_of(e), e)
        if keys is None:
            keys, cnt, first = k, c, f
            continue
        k, perm = torch.sort(torch.cat([keys, k]), stable=True)
        c = torch.cat([cnt, c])[perm]
        f = torch.cat([first, f])[perm]
        del perm
        idx, _ = runs(k)
        ends = torch.cat([idx[1:], torch.tensor([len(k)], device=k.device)]) - 1
        cs = torch.cumsum(c, 0)[ends]
        keys, cnt, first = k[idx], torch.diff(cs, prepend=torch.zeros(1, dtype=cs.dtype, device=cs.device)), f[idx]
        del k, c, f, cs
    return keys, cnt, first


# ---------------------------------------------------------------- exact words

class Words:
    """The exact-word counts of fold.count_words, which do not depend on the kinds, and what
    is needed to add any counter's sums over the words of a kind afterwards (sums).

    lv[n] = the grams of n words: keys in order (as key ^ SIGN), count, and, for the gram as
    a context of the level above, the total and how many followers were seen 1, 2, 3+ times.
    """

    def __init__(self, sym, parts=1, forget=(), piece=100_000_000):
        """parts > 1 or forget: see big() (more text than one sort can hold; runs seen once left out)."""
        if parts > 1 or forget:
            self.big(sym, max(1, parts), tuple(sorted(forget)), piece)
            return
        dev = sym.device
        N = len(sym)
        nk = np.zeros((ORDER + 1, 6), dtype=np.int64)
        self.lv = {}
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
            self.lv[n] = (keys, cnt.int(), *stats)
            last = sym[first]
            if n > 1:
                ck = word_keys(sym, first - 1, n - 1)
                pend = group(ck ^ SIGN, cnt)
                self.levels.append((n, ck, last, cnt.int()))
                mask = torch.zeros(N, dtype=torch.bool, device=dev)
                mask[first] = True
                mask[n - 2] = True                 # the text starts here: the first n - 1 words are counted once as they are
                ev = mask.nonzero().squeeze(1)
                del mask
            else:
                empty_context(nk, cnt)
                self.single = (last, cnt)
            del first, cnt, keys
        self.nk = nk
        self.keys = sum(len(v[0]) for v in self.lv.values())

    def big(self, sym, parts, forget, piece):
        """The same counts for a text too long to sort at once, and, for the orders in `forget`
        (the longest ones), without the runs seen once.

        In parts: the sightings of a level are dealt into `parts` heaps by their context (the
        words before the last one), so every run and every context is whole inside one heap, and
        a heap is counted as the whole level was. Nothing is approximate: with forget = () the
        tables are those of the one sort.

        Forgetting (tests/forget.py, DEVLOG "Forgetting runs seen once"): a run of a forgetting
        order that was seen once gives its whole count to the shorter run (the first discount of
        that order is 1, switched by column 5 of the counts of counts), so the table need not
        hold it. Kept are the runs counted twice or more, and every context that the look-up of
        such a run passes through: its own context, and the shorter endings of that context
        (`need` marks the places where such contexts end). Scores are the same as with the full
        table and the switch."""
        dev = sym.device
        N = len(sym)
        assert all(n in forget for n in range(min(forget), ORDER + 1)) if forget else True, "forgetting orders must be the longest ones"
        assert not forget or min(forget) >= 2
        nk = np.zeros((ORDER + 1, 6), dtype=np.int64)
        for n in forget:
            nk[n, 5] = 1
        self.lv = {}
        self.levels = []
        zero = lambda n, dt: torch.zeros(n, dtype=dt, device=dev)       # noqa: E731
        sight = zero(N, torch.bool)                # the sightings of the level being counted
        sight[ORDER - 1:] = True
        need = zero(N, torch.bool)                 # places where a context ends that the kept runs above need
        pend = None

        def need_keys(m):                          # the runs of m words that end at the needed places, in key order
            out = [zero(0, torch.int64)]
            for a in range(0, N, piece):
                q = places(need, a, min(N, a + piece))
                if len(q):
                    out.append(torch.unique(word_keys(sym, q, m) ^ SIGN))
            return torch.unique(torch.cat(out))

        def heap(n, b):                            # the sightings of level n whose context falls into heap b, in text order
            out = []
            for a in range(0, N, piece):
                q = places(sight, a, min(N, a + piece))
                if parts > 1 and len(q):
                    h = word_keys(sym, q - 1, n - 1)
                    q = q[((h >> 21) & 0xFFFFF) % parts == b]
                out.append(q)
            return torch.cat(out)

        def attach(keys, pend):                    # this level's runs are the contexts of the level above
            if pend is None:
                return [None] * 4
            at = torch.searchsorted(keys, pend[0])
            stats = []
            for v in pend[1:]:
                f = zero(len(keys), torch.int32)
                f[at] = v
                stats.append(f)
            return stats

        for n in range(ORDER, 1, -1):
            fg = n in forget
            nxt = zero(N, torch.bool)
            nxt[n - 2] = True                      # the text starts here: the first n - 1 words are counted once as they are
            as_gram = need_keys(n) if fg else None
            as_ctx = need_keys(n - 1) if fg else None
            p_lv, p_lev, p_ctx = [], [], []
            for b in range(parts):
                e = heap(n, b)
                if len(e) == 0:
                    continue
                keys, cnt, first = level(word_keys(sym, e, n) ^ SIGN, e)
                del e
                for c in range(1, 5):
                    nk[n, c] += int((cnt == c).sum())
                nxt[first] = True
                ck = word_keys(sym, first - 1, n - 1)
                last = sym[first]
                ctx = group(ck ^ SIGN, cnt)
                cnt = cnt.int()
                if fg:
                    two = cnt >= 2
                    need[first[two] - 1] = True
                    keep = two | member(as_gram, keys)
                    p_lv.append((keys[keep], cnt[keep]))
                    p_lev.append((ck[two], last[two], cnt[two]))
                    keep = (ctx[1] > ctx[2]) | member(as_ctx, ctx[0])
                    p_ctx.append([x[keep] for x in ctx])
                    del two, keep
                else:
                    p_lv.append((keys, cnt))
                    p_lev.append((ck, last, cnt))
                    p_ctx.append(ctx)
                del keys, cnt, first, ck, last, ctx
            del as_gram, as_ctx
            keys, perm = torch.sort(torch.cat([x[0] for x in p_lv]))
            cnt = torch.cat([x[1] for x in p_lv])[perm]
            del p_lv, perm
            self.lv[n] = (keys, cnt, *attach(keys, pend))
            self.levels.append((n, torch.cat([x[0] for x in p_lev]), torch.cat([x[1] for x in p_lev]), torch.cat([x[2] for x in p_lev])))
            del p_lev
            ck, perm = torch.sort(torch.cat([x[0] for x in p_ctx]))
            pend = [ck] + [torch.cat([x[j] for x in p_ctx])[perm] for j in range(1, 5)]
            del p_ctx, perm, ck
            sight = nxt
        del need
        # single words: how many of the sightings left each of them has
        V = 0
        for a in range(0, N, piece):
            V = max(V, int(sym[a:a + piece].max()) + 1)
        per = zero(V, torch.int64)
        for a in range(0, N, piece):
            q = places(sight, a, min(N, a + piece))
            per += torch.bincount(sym[q].long(), minlength=V)
        del sight
        ids = per.nonzero().squeeze(1)
        keys, perm = torch.sort(word_keys(ids, torch.arange(len(ids), device=dev), 1) ^ SIGN)
        last, cnt = ids[perm].to(sym.dtype), per[ids][perm]
        count_of_counts(nk, 1, cnt)
        empty_context(nk, cnt)
        self.lv[1] = (keys, cnt.int(), *attach(keys, pend))
        self.single = (last, cnt)
        self.nk = nk
        self.keys = sum(len(v[0]) for v in self.lv.values())

    def table(self):
        """The same counts as one table that kn.find reads (for the scoring code of fold.py)."""
        W = Table()
        W.keys, (W.cnt, W.tot, W.n1, W.n2, W.n3) = merge_pack([self.lv[n] for n in sorted(self.lv)], 5)
        W.nk = self.nk
        return W

    def sums(self, kind):
        """kind: the kind of every spelling, on the device. The counts summed over the words of a kind."""
        return Sums(self, kind)


class Sums:
    """fold.count_words' second table: for a context and a kind, the counts of all words of
    that kind after the context (lv[n]: keys in order, the sum, and how many of the words
    were seen 1, 2, 3+ times there); usum the same with no context."""

    def __init__(self, w, kind):
        C = int(kind.max()) + 1
        self.lv = {n: group(mix(ck, kind[last.long()].long()) ^ SIGN, cnt) for n, ck, last, cnt in w.levels}
        last, cnt = w.single
        k = kind[last.long()].long()
        self.usum = np.zeros((C, 4), dtype=np.int64)
        for col, v in enumerate((cnt, cnt == 1, cnt == 2, cnt >= 3)):
            self.usum[:, col] = torch.bincount(k, weights=v.double(), minlength=C).cpu().numpy().astype(np.int64)
        self.keys = sum(len(v[0]) for v in self.lv.values())

    def table(self):
        gkeys, (gsum, g1, g2, g3) = merge_pack([self.lv[n] for n in sorted(self.lv)], 4)
        return gkeys, gsum, g1, g2, g3, self.usum


# ---------------------------------------------------------------- kinds after kinds

class Views:
    """What the plain reading shows before each word of a text (rules.show, fold.PLAIN): the
    kinds of the words before it, back to the last sentence end. view(lev, at) = chain.view_key
    of the nearest `lev` of them, for the words at places `at`."""

    def __init__(self, ks, is_end, none, salt=0, piece=50_000_000):
        """ks may be 32-bit: it is kept as it comes, and the floor is a 32-bit array made a piece
        of the text at a time (12 bytes a word less than before, the same views)."""
        N = len(ks)
        self.floor = torch.empty(N, dtype=torch.int32, device=ks.device)      # the farthest word in sight: the last sentence end before each word
        last = 0
        for a in range(0, N, piece):
            b = min(N, a + piece)
            pos = torch.arange(a, b, device=ks.device)
            e = torch.cummax(torch.where(is_end[ks[a:b].long()], pos, torch.full_like(pos, -1)), 0)[0].clamp_(min=last)
            self.floor[a] = last
            self.floor[a + 1:b] = e[:-1]
            last = int(e[-1])
        self.ks = ks
        self.none = none
        self.salt = salt

    def view(self, lev, at):
        h = torch.full_like(at, s64((lev + 1 + self.salt) * int(kn.M2)))
        if lev == 0:
            return h
        lo = self.floor[at]
        for j in range(lev, 0, -1):
            p = at - j
            item = torch.where(p >= lo, self.ks[p.clamp(min=0)].long(), torch.full_like(at, self.none))
            h = step(h, item)
        return fix0(h)


class Kinds:
    """The counts of fold.count_kinds for the plain reading (fold.PLAIN): which kind follows
    the last `levels` kinds, blurred by dropping the farthest, back to the sentence end.
    gram[lev] = (keys in order, count), ctx[lev] = (keys, total, seen once, twice, 3+).

    ks: the kind of every word of the text, on the device. is_end[k]: kind k ends a sentence.
    """

    def __init__(self, ks, is_end, none, levels=4, salt=0, piece=0):
        """piece > 0: the sightings are sorted that many at a time (level_in_pieces), for a text
        too long to sort at once. The counts are the same."""
        dev = ks.device
        N = len(ks)
        v = Views(ks, is_end, none, salt)
        self.none, self.salt, self.levels = none, salt, levels
        nk = np.zeros((levels + 2, 6), dtype=np.int64)
        self.gram, self.ctx = {}, {}
        self.far = {}                              # levels 3 and up: of every run its context, its last kind and its count (spot_card.Lay)
        ev = torch.arange(N, device=dev)
        for lev in range(levels, -1, -1):
            if piece and len(ev) > piece:
                keys, cnt, first = level_in_pieces(lambda e: with_kind(v.view(lev, e), v.ks[e].long()) ^ SIGN, ev, piece)
            else:
                ck = v.view(lev, ev)
                keys, cnt, first = level(with_kind(ck, v.ks[ev].long()) ^ SIGN, ev)
                del ck
            del ev
            count_of_counts(nk, lev + 1, cnt)
            self.gram[lev] = (keys, cnt.int())
            if lev > 0:
                ck = v.view(lev, first)
                if lev >= 3:
                    self.far[lev] = (ck, v.ks[first].int(), cnt.int())
                self.ctx[lev] = group(ck ^ SIGN, cnt)
                del ck
                mask = torch.zeros(N, dtype=torch.bool, device=dev)
                mask[first] = True
                ev = mask.nonzero().squeeze(1)
                del mask
            else:
                empty_context(nk, cnt)
        self.nk = nk
        self.keys = sum(len(g[0]) for g in self.gram.values()) + sum(len(c[0]) for c in self.ctx.values())

    def table(self):
        blocks = [(k, c, None, None, None, None) for k, c in self.gram.values()]
        blocks += [(k, None, t, a1, a2, a3) for k, t, a1, a2, a3 in self.ctx.values()]
        T = Table()
        T.keys, (T.cnt, T.tot, T.n1, T.n2, T.n3) = merge_pack(blocks, 5)
        T.nk = self.nk
        return T


# ---------------------------------------------------------------- scoring on the device

def look(keys, want):
    """Where each wanted key is in a list in order, and whether it is there."""
    i = torch.searchsorted(keys, want).clamp_(max=len(keys) - 1)
    return i, keys[i] == want


def discount(d, c):
    """The Kneser-Ney discount of a count: nothing for 0, d[0] for 1, d[1] for 2, d[2] for more."""
    z = torch.zeros(len(c), dtype=torch.float64, device=c.device)
    return torch.where(c == 0, z, torch.where(c == 1, z + d[0], torch.where(c == 2, z + d[1], z + d[2])))


def words_before(sym, pos, n):
    """word_keys for places where fewer than n words may stand before (those keys are not used)."""
    h = torch.full_like(pos, s64(n * int(kn.M2)))
    for d in range(n - 1, -1, -1):
        h = step(h, sym[(pos - d).clamp(min=0)].long())
    return fix0(h)


class Counter:
    """One counter (kinds only) that scores on the device what fold.score scores: the kinds
    before say which kind comes next, the exact words before say which word of that kind."""

    def __init__(self, words, kind, end, W, G, K, is_end):
        self.words = list(words)
        self.wid = {w: i for i, w in enumerate(self.words)}
        self.kind = [kind.astype(np.int32)]        # kinds of the spellings, and of words met later (ids)
        self.endings = end
        self.C = int(kind.max()) + 1
        self.V = len(words)
        self.W, self.G, self.K = W, G, K
        dev = W.lv[1][0].device
        self.is_end = torch.from_numpy(is_end).to(dev)
        self.tshare = torch.from_numpy(np.bincount(kind, minlength=self.C) / float(self.V)).to(dev)
        self.usum = torch.from_numpy(G.usum.astype(np.float64)).to(dev)

    def ids(self, toks):
        """Word ids; a word the text never showed gets a kind from its ending (fold.Fold.ids)."""
        out = np.empty(len(toks), dtype=np.int32)
        for j, w in enumerate(toks):
            i = self.wid.get(w)
            if i is None:
                i = len(self.words)
                self.words.append(w)
                self.wid[w] = i
                self.kind.append(np.array([np.argmax(self.endings.logp(w))], dtype=np.int32))
            out[j] = i
        return out

    def score(self, sym, spans):
        """log2 P of every word inside the spans (zero elsewhere); span = (first word that may
        be used as context, first word scored, end). The same numbers as fold.score."""
        W, G, K = self.W, self.G, self.K
        dev = self.tshare.device
        self.kind = [np.concatenate(self.kind)]
        sym = torch.from_numpy(np.asarray(sym, dtype=np.int32)).to(dev)
        ks = torch.from_numpy(self.kind[0]).to(dev)[sym.long()].long()
        sp = torch.from_numpy(np.asarray(spans, dtype=np.int64)).to(dev)
        size = sp[:, 2] - sp[:, 1]
        first = torch.repeat_interleave(torch.cumsum(size, 0) - size, size)
        pos = torch.repeat_interleave(sp[:, 1], size) + torch.arange(int(size.sum()), device=dev) - first
        hist = (pos - torch.repeat_interleave(sp[:, 0], size)).clamp(max=ORDER - 1)
        k = ks[pos]
        f64 = torch.float64
        # the exact words: what they give the word (pw) and what they give all words of its kind (pm)
        nk = W.nk
        pw = torch.full((len(pos),), 1.0 / self.V, dtype=f64, device=dev)
        pm = self.tshare[k]
        t0 = float(nk[0, 0])
        if t0 > 0:
            d = kn._discounts(nk, 1)
            gamma = d[0] * nk[0, 1] + d[1] * nk[0, 2] + d[2] * nk[0, 3]
            i, hit = look(W.lv[1][0], word_keys(sym, pos, 1) ^ SIGN)
            c = torch.where(hit, W.lv[1][1][i], 0)
            pw = ((c - discount(d, c)).clamp(min=0.0) + gamma * pw) / t0
            u = self.usum[k]
            pm = (u[:, 0] - d[0] * u[:, 1] - d[1] * u[:, 2] - d[2] * u[:, 3] + gamma * pm) / t0
        alive = torch.ones(len(pos), dtype=torch.bool, device=dev)
        for n in range(2, ORDER + 1):
            ckey = words_before(sym, pos - 1, n - 1)
            keys, _, tot, a1, a2, a3 = W.lv[n - 1]
            i, hit = look(keys, ckey ^ SIGN)
            t = tot[i]
            ok = alive & (hist >= n - 1) & hit & (t > 0)
            if not bool(ok.any()):
                break
            d = kn._discounts(nk, n)
            gamma = d[0] * a1[i].double() + d[1] * a2[i].double() + d[2] * a3[i].double()
            t = t.double()
            j, hit = look(W.lv[n][0], words_before(sym, pos, n) ^ SIGN)
            c = torch.where(hit, W.lv[n][1][j], 0)
            pw = torch.where(ok, ((c - discount(d, c)).clamp(min=0.0) + gamma * pw) / t, pw)
            gkeys, gsum, g1, g2, g3 = G.lv[n]
            j, hit = look(gkeys, mix(ckey, k) ^ SIGN)
            num = gsum[j].double() - d[0] * g1[j].double() - d[1] * g2[j].double() - d[2] * g3[j].double()
            num = torch.where(hit, num, torch.zeros((), dtype=f64, device=dev))
            pm = torch.where(ok, (num + gamma * pm) / t, pm)
            alive = ok
        # the kinds before: which kind comes next (chain.prob on the plain reading)
        nk = K.nk
        pk = torch.full((len(pos),), 1.0 / self.C, dtype=f64, device=dev)
        t0 = float(nk[0, 0])
        if t0 > 0:
            v = Views(ks, self.is_end, K.none, K.salt)
            alive = torch.ones(len(pos), dtype=torch.bool, device=dev)
            for lev in range(K.levels + 1):
                ck = v.view(lev, pos)
                d = kn._discounts(nk, lev + 1)
                if lev == 0:
                    ok = alive
                    gamma = d[0] * nk[0, 1] + d[1] * nk[0, 2] + d[2] * nk[0, 3]
                    t = t0
                else:
                    keys, tot, a1, a2, a3 = K.ctx[lev]
                    i, hit = look(keys, ck ^ SIGN)
                    t = tot[i]
                    ok = alive & hit & (t > 0)
                    if not bool(ok.any()):
                        break
                    gamma = d[0] * a1[i].double() + d[1] * a2[i].double() + d[2] * a3[i].double()
                    t = t.double()
                j, hit = look(K.gram[lev][0], with_kind(ck, k) ^ SIGN)
                c = torch.where(hit, K.gram[lev][1][j], 0)
                pk = torch.where(ok, ((c - discount(d, c)).clamp(min=0.0) + gamma * pk) / t, pk)
                alive = ok
        lp = torch.log2(pk * (pw / pm).clamp(max=1.0))
        out = torch.zeros(len(sym), dtype=f64, device=dev)
        out[pos] = lp
        return out.cpu().numpy()


def count_words(sym, kinds):
    """sym: the text as word ids, on the device. kinds: one list of kinds (kind of every
    spelling, on the device) per counter. Returns the exact-word counts and each counter's sums."""
    w = Words(sym)
    return w, [w.sums(k) for k in kinds]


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
    Everything stays on the device. Each counter is scored as soon as it is made and then
    dropped, so the device holds the shared exact-word counts and one counter. The clock
    stops while a counter is scored."""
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
    kinfo, t_kinds, t_tables, keys, hl, el = {}, [], [], {"words": w.keys, "sums": [], "kinds": []}, [], []
    for C in Cs:
        t1 = time.time()
        kind, end, kinfo[str(C)] = co.learn(C, threads, log=lambda *a: None)
        t2 = time.time()
        tk = torch.from_numpy(kind.astype(np.int32)).to(dev)
        is_end = ends(kind, words, int(kind.max()) + 1)
        g = w.sums(tk)
        K = Kinds(tk[sym.long()], torch.from_numpy(is_end).to(dev), 2 * (int(kind.max()) + 1))
        m = Counter(words, kind, end, w, g, K, is_end)
        del tk
        sync()
        t3 = time.time()
        seconds += t3 - t1
        t_kinds.append(t2 - t1)
        t_tables.append(t3 - t2)
        keys["sums"].append(g.keys)
        keys["kinds"].append(K.keys)
        np.save(os.path.join(D.DATA, "kinds_fast_%d_%d.npy" % (n, C)), kind)
        hl.append(m.score(held, hs)[1:])
        if half != "none":
            el.append(m.score(m.ids(toks), spans))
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
        # log2 P of every exam sentence (good, bad, good, bad, ...) under the counters together: for pod/pair.py
        np.save(os.path.join(HERE, "runs", "fast_%s_exam.npy" % tag), np.add.reduceat(mixture(el), spans[:, 0]))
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
    w, G = count_words(sym, [kind])
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    sync()
    t1 = time.time()
    Kd = Kinds(kind[sym.long()], torch.from_numpy(old.is_end).to(dev), old.none)
    sync()
    t2 = time.time()
    print("fast.py on %s: words %.1f s, kinds %.1f s" % (dev, t1 - t0, t2 - t1), flush=True)
    W, g, K = w.table(), G[0].table(), Kd.table()
    print("  as tables for fold.py's scoring: %.1f s more" % (time.time() - t2), flush=True)
    ok = same_table("exact words", old.W.keys, (old.W.cnt, old.W.tot, old.W.n1, old.W.n2, old.W.n3),
                    W.keys, (W.cnt, W.tot, W.n1, W.n2, W.n3))
    ok &= bool(np.array_equal(old.W.nk, W.nk))
    print("  counts of counts       %s" % ("the same" if np.array_equal(old.W.nk, W.nk) else "DIFFERENT"))
    ok &= same_table("sums over a kind", old.gkeys, (old.gsum, old.g1, old.g2, old.g3), g[0], g[1:5])
    ok &= bool(np.array_equal(old.usum, g[5]))
    print("  sums, no context       %s" % ("the same" if np.array_equal(old.usum, g[5]) else "DIFFERENT"))
    ok &= same_table("kinds after kinds", old.K.keys, (old.K.cnt, old.K.tot, old.K.n1, old.K.n2, old.K.n3),
                     K.keys, (K.cnt, K.tot, K.n1, K.n2, K.n3))
    ok &= bool(np.array_equal(old.knk[0], K.nk))
    print("  their counts of counts %s" % ("the same" if np.array_equal(old.knk[0], K.nk) else "DIFFERENT"))
    # the same scores: fold.py's scoring through the sorted tables, and the scoring on the device
    seg = held[:200_000]
    a = old.score_ids(seg)
    t0 = time.time()
    m = Counter(words, old.kind[:len(words)], old.endings, w, G[0], Kd, old.is_end)
    c = m.score(seg, np.array([(0, 1, len(seg))]))[1:]
    sync()
    t_dev = time.time() - t0
    old.W = W
    old.gkeys, old.gsum, old.g1, old.g2, old.g3, old.usum = g
    old.K = K
    old.knk = K.nk[None]
    t0 = time.time()
    b = old.score_ids(seg)
    same = np.array_equal(a, b)
    print("  scores of %d held-out words: %s (%.4f bits per word, %.1f s through the sorted tables)" % (
        len(a), "the same to the last bit" if same else "DIFFERENT, largest gap %.3g" % np.abs(a - b).max(), -a.mean(), time.time() - t0))
    gap = float(np.abs(a - c).max())
    print("  scored on the device: %s (largest gap %.3g bits on one word, %.1f s)" % (
        "the same to the last bit" if gap == 0 else ("the same to 12 places" if gap < 1e-12 else "DIFFERENT"), gap, t_dev))
    same = same and gap < 1e-9
    print("ALL THE SAME" if ok and same else "NOT THE SAME")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 400)
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")], sys.argv[4] if len(sys.argv) > 4 else "run",
            sys.argv[5] if len(sys.argv) > 5 else "dev")
