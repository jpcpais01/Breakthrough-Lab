"""Small checks of the two counting machines. Run: python tests/test_small.py"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kn import KN
from rhyme import Rhyme, default_params, NR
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


def test_kn_sums_to_one():
    V = 50
    s = toy_stream(20000, V)
    m = KN(V, bits=18)
    lp = m.read(s, 0, len(s))
    print("KN toy bits/word, second half: %.3f (uniform would be %.3f)" % (-lp[10000:].mean(), np.log2(V)))
    for ctx in ([3], [3, 7], [1, 2, 3, 4], [9, 9, 9, 9, 9, 9]):
        tot = 0.0
        for w in range(V):
            tot += 2.0 ** m.score(ctx + [w])[-1]
        assert abs(tot - 1.0) < 1e-9, (ctx, tot)
    print("KN probabilities sum to 1")


def test_rhyme_sums_to_one():
    V = 50
    s = toy_stream(20000, V)
    for name, flags in (("full", {}), ("sameness off", {R.P_USE_SAME: 0.0, R.P_USE_SEAT: 0.0})):
        par = default_params()
        for k, v in flags.items():
            par[k] = v
        m = Rhyme(V, 40000, hbits=18, sbits=16, params=par)
        t0 = time.time()
        lp = m.read(s)
        dt = time.time() - t0
        print("Rhyme (%s) toy bits/word, second half: %.3f, %.0f words/s incl. compile" % (name, -lp[10000:].mean(), len(s) / dt))
        state = [a.copy() for a in (m.last_occ, m.aligned, m.lam, m.uni, m.trust, m.HC, m.Spaid, m.best)]
        for ctx in ([3], [3, 7], [1, 2, 3, 4], [9, 9, 9, 9, 9, 9], list(s[100:140])):
            tot = 0.0
            for w in range(V):
                tot += 2.0 ** m.score(list(ctx) + [w])[-1]
            assert abs(tot - 1.0) < 1e-6, (name, ctx, tot)
        after = (m.last_occ, m.aligned, m.lam, m.uni, m.trust, m.HC, m.Spaid, m.best)
        for a, b in zip(state, after):
            assert np.array_equal(a, b), "frozen scoring changed the model"
        print("Rhyme (%s) probabilities sum to 1, frozen scoring leaves no trace" % name)


def test_rhyme_repeat():
    """A sentence read many times must become almost certain."""
    V = 30
    sent = [5, 6, 7, 8, 9, 10, 11, 12]
    m = Rhyme(V, 20000, hbits=16, sbits=14)
    lp = m.read(sent * 50)
    print("repeat: bits/word first pass %.2f, last pass %.3f" % (-lp[1:8].mean(), -lp[-8:].mean()))
    assert -lp[-8:].mean() < 0.2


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
    for flags, label in (({}, "full"), ({R.P_USE_SEAT: 0.0}, "seat off"), ({R.P_USE_SAME: 0.0, R.P_USE_SEAT: 0.0}, "sameness off")):
        par = default_params()
        for k, v in flags.items():
            par[k] = v
        m = Rhyme(V, 20000, hbits=16, sbits=14, params=par)
        lp = m.read([ix[w] for w in stream])
        ctx = ". mary gave john a book . john thanked".split()
        right = 2.0 ** m.score([ix[w] for w in ctx + ["mary"]])[-1]
        wrong = 2.0 ** m.score([ix[w] for w in ctx + ["john"]])[-1]
        other = 2.0 ** m.score([ix[w] for w in ctx + ["ana"]])[-1]
        print("seat (%s): P(mary)=%.3f P(john)=%.3f P(ana)=%.3f | stream bits/word last third %.3f"
              % (label, right, wrong, other, -lp[2 * len(lp) // 3:].mean()))
        print("   route shares:", " ".join("%.2f" % x for x in m.lam))


if __name__ == "__main__":
    test_kn_sums_to_one()
    test_rhyme_sums_to_one()
    test_rhyme_repeat()
    test_seat()
