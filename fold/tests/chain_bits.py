"""Held-out bits for the next kind under different chains of views (no folding)."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, rules as R, chain as CH

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
C = 400
n = len(train)
kind = np.load(os.path.join(D.DATA, "kinds_%d_%d.npy" % (n, C)))
Ck = int(kind.max()) + 1
ks = kind[train].astype(np.int32)
hk = kind[held].astype(np.int32)
is_end = np.zeros(Ck + 1, dtype=np.bool_)
wid = {w: i for i, w in enumerate(words)}
for w in (".", "?", "!"):
    is_end[kind[wid[w]]] = True
gmap = np.zeros((3, Ck + 1), dtype=np.int32)
gmap[0] = np.arange(Ck + 1)
for g, S in ((1, 64), (2, 16)):
    gmap[g, :Ck] = np.load(os.path.join(D.DATA, "coarse_%d_%d_%d.npy" % (n, C, S)))
    gmap[g, Ck] = Ck
T = np.full((Ck, Ck), -1, dtype=np.int32)
X = np.zeros((n, R.WIDTH), dtype=np.int16)
R.tops(ks, T, is_end, Ck, X)
XH = np.zeros((len(hk), R.WIDTH), dtype=np.int16)
R.tops(hk, T, is_end, Ck, XH)
half = len(hk) // 2

H = R.HY
def fu(views):
    return tuple((v[0], v[1], "full") for v in views)
SPECS = {
 "fine": CH.FINE,
 "fine_full": fu(CH.FINE),
 # every item blurred before it is dropped; blurred views count every sighting
 "soft": (((4, 3, 2, 1), (0, 0, 0, 0)), ((4, 3, 2, 1), (1, 0, 0, 0), "full"), ((3, 2, 1), (0, 0, 0)), ((3, 2, 1), (1, 0, 0), "full"),
          ((2, 1), (0, 0)), ((2, 1), (1, 0), "full"), ((2, 1), (2, 0), "full"), ((1,), (0,))),
 "soft_full": fu((((4, 3, 2, 1), (0, 0, 0, 0)), ((4, 3, 2, 1), (1, 0, 0, 0)), ((3, 2, 1), (0, 0, 0)), ((3, 2, 1), (1, 0, 0)),
          ((2, 1), (0, 0)), ((2, 1), (1, 0)), ((2, 1), (2, 0)), ((1,), (0,)))),
 "soft_kn": (((4, 3, 2, 1), (0, 0, 0, 0)), ((4, 3, 2, 1), (1, 0, 0, 0)), ((3, 2, 1), (0, 0, 0)), ((3, 2, 1), (1, 0, 0)),
          ((2, 1), (0, 0)), ((2, 1), (1, 0)), ((2, 1), (2, 0)), ((1,), (0,))),
}
for name in sys.argv[1:]:
    t0 = time.time()
    ch = CH.Chain(SPECS[name], bits=26)
    ch.count(ks, X, gmap, 0, n)
    p = ch.probs(hk, XH, gmap, Ck, half, len(hk))
    print("%-8s %.4f bits per kind | table %.0f%% full | %.0f s" % (name, -np.log2(p).mean(), 100 * (ch.keys != 0).mean(), time.time() - t0), flush=True)
