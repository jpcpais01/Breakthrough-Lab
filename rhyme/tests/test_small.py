"""Small checks of the two counting machines. Run: python tests/test_small.py"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kn import KN
import rhyme as R


def toy_stream(n, vocab, seed=0):
    """A stream with real structure: a random sparse Markov chain of order 2."""
    rng = np.random.RandomState(seed)
    nxt = rng.randint(0, vocab, size=(vocab, vocab, 3))
    out = np.zeros(n, dtype=np.int32)
    out[0], out[1] = 1, 2
    for i in range(2, n):
        if rng.rand() < 0.1:
            out[i] = rng.randint(vocab)
        else:
            out[i] = nxt[out[i - 2], out[i - 1], rng.randint(3)]
    return out


def class_stream(n, seed=0):
    """Words come in kinds; the grammar is over kinds. 8 kinds of 12 words, 4 loners."""
    rng = np.random.RandomState(seed)
    kinds, per = 8, 12
    V = kinds * per + 4
    nxt = rng.randint(0, kinds, size=(kinds, kinds, 2))
    k1, k2 = 0, 1
    out = np.zeros(n, dtype=np.int32)
    for i in range(n):
        k3 = nxt[k1, k2, rng.randint(2)] if rng.rand() < 0.9 else rng.randint(kinds)
        # a skewed choice inside the kind, so that many word pairs are rare
        w = min(per - 1, int(rng.exponential(2.5)))
        out[i] = 4 + k3 * per + w
        k1, k2 = k2, k3
    return out, V


def make(V, n, flags=None):
    par = R.default_params()
    for k, v in (flags or {}).items():
        par[R.NAMES.index(k)] = v
    return R.Rhyme(V, n + 8192, bits=18, params=par)


def test_kn_sums_to_one():
    V = 50
    s = toy_stream(20000, V)
    m = KN(V, len(s), bits=18)
    lp = m.read(s)
    print("KN toy bits/word, second half: %.3f (uniform would be %.3f)" % (-lp[10000:].mean(), np.log2(V)))
    for ctx in ([3], [3, 7], [1, 2, 3, 4], [9, 9, 9, 9, 9, 9]):
        tot = sum(2.0 ** m.score(ctx + [w])[-1] for w in range(V))
        assert abs(tot - 1.0) < 1e-9, (ctx, tot)
    print("KN probabilities sum to 1")


def test_rhyme_sums_to_one():
    cs, CV = class_stream(20000)
    for sname, s, V in (("order-2 chain", toy_stream(20000, 50), 50), ("kinds", cs, CV)):
        k = KN(V, len(s), bits=18)
        print("%s: 5-gram %.3f bits/word in the second half" % (sname, -k.read(s)[10000:].mean()))
        for name, flags in (("full", {}), ("sameness off", {"use_same": 0.0, "use_seat": 0.0})):
            m = make(V, len(s), flags)
            t0 = time.time()
            lp = m.read(s)
            dt = time.time() - t0
            print("   Rhyme (%s) %.3f bits/word, %.0f words/s" % (name, -lp[10000:].mean(), len(s) / dt))
            keep = ("last_occ", "aligned", "lamA", "lamB", "lamN", "uni", "W", "CsL", "CsR", "Cn", "kind", "U", "nmem", "sc", "k2keys", "k2cnt", "k2tot", "k3keys", "k3cnt", "k3tot", "keys", "cnt", "where", "Nb", "NbL", "NbR", "nk", "tot")
            state = [getattr(m, a).copy() for a in keep]
            worst = 0.0
            for ctx in ([3], [3, 7], [1, 2, 3, 4], [9, 9, 9, 9, 9, 9], list(s[100:140]), list(s[5000:5012])):
                tot = sum(2.0 ** m.score(list(ctx) + [w])[-1] for w in range(V))
                assert tot < 1.0 + 1e-6, (name, ctx, tot)
                if name != "full":
                    assert abs(tot - 1.0) < 1e-6, (name, ctx, tot)
                worst = min(worst, tot - 1.0)
            for a, b in zip(state, [getattr(m, a) for a in keep]):
                assert np.array_equal(a, b), "frozen scoring changed the model"
            print("   probabilities sum to at most 1 (largest shortfall %.4f), frozen scoring leaves no trace" % -worst)


def test_rhyme_repeat():
    """A sentence read many times must become almost certain."""
    V = 30
    sent = [5, 6, 7, 8, 9, 10, 11, 12]
    m = make(V, 20000)
    lp = m.read(sent * 50)
    print("repeat: bits/word first pass %.2f, last pass %.3f" % (-lp[1:8].mean(), -lp[-8:].mean()))
    assert -lp[-8:].mean() < 0.3


def test_seat():
    """Mary gave John a book . John thanked ?  ->  Mary, never seen in that seat."""
    words = "<unk> ana rui mary john eva tom gave a pen book cup . thanked the dog cat ran saw and then".split()
    ix = {w: i for i, w in enumerate(words)}
    V = len(words)
    rng = np.random.RandomState(1)
    names_seen = ["ana", "rui", "eva", "tom"]
    things = ["pen", "book", "cup"]
    filler = ["the dog ran .", "the cat ran .", "the dog saw the cat .", "then the cat saw the dog ."]
    stream = []
    for k in range(300):
        a, b = rng.choice(names_seen, 2, replace=False)
        stream += ("%s gave %s a %s . %s thanked %s ." % (a, b, rng.choice(things), b, a)).split()
        stream += filler[rng.randint(4)].split()
    for flags, label in (({}, "full"), ({"use_seat": 0.0}, "seat off"), ({"use_same": 0.0, "use_seat": 0.0}, "sameness off")):
        m = make(V, 20000, flags)
        lp = m.read([ix[w] for w in stream])
        ctx = ". mary gave john a book . john thanked".split()
        right = 2.0 ** m.score([ix[w] for w in ctx + ["mary"]])[-1]
        wrong = 2.0 ** m.score([ix[w] for w in ctx + ["john"]])[-1]
        other = 2.0 ** m.score([ix[w] for w in ctx + ["ana"]])[-1]
        print("seat (%s): P(mary)=%.3f P(john)=%.3f P(ana)=%.3f | stream bits/word last third %.3f"
              % (label, right, wrong, other, -lp[2 * len(lp) // 3:].mean()))
        print("   route shares:", " ".join("%.2f" % x for x in ((m.lamA + 0.25) / (m.lamB + 5.0)).mean(0)))


if __name__ == "__main__":
    test_kn_sums_to_one()
    test_rhyme_sums_to_one()
    test_rhyme_repeat()
    test_seat()
