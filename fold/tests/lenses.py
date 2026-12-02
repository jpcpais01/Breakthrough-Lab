"""Several counters that sort words into kinds by a different company each, together.

    python tests/lenses.py score skip1 400     # kinds by the words two away, then the usual counter with those kinds
    python tests/lenses.py score sent 400      # kinds by the other words of the same sentence
    python tests/lenses.py score skip2 400     # kinds by the words three away
    python tests/lenses.py combine near:400 near:200 near:300 skip1:400 sent:400 skip2:400 skip1:200

"near" is the counter as raced (kinds by the words right next to a word; saved by tests/many.py).
The sorting code is unchanged: it is fed the text re-ordered so that the pairs it sees are the
pairs of that way. Rules and line: DEVLOG.md, "João's idea".
"""
import sys, os, time, pickle, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F, kinds as K

RUNS = os.path.join(F.HERE, "runs")


def reordered(train, starts, words, way):
    if way == "skip1":
        return np.concatenate([train[0::2], train[1::2]])
    if way == "skip2":
        return np.concatenate([train[0::3], train[1::3], train[2::3]])
    if way == "sent":                               # each sentence shuffled: neighbours become sentence-mates
        wid = {w: i for i, w in enumerate(words)}
        end = np.zeros(len(words), dtype=bool)
        for p in (".", "?", "!"):
            end[wid[p]] = True
        n = len(train)
        cut = np.zeros(n + 1, dtype=bool)
        cut[starts[starts <= n]] = True
        cut[1:][end[train]] = True
        cut[0] = True; cut[n] = True
        sid = np.cumsum(cut[:n]) - 1                # sentence of every word
        rng = np.random.default_rng(0)
        key = sid.astype(np.float64) + rng.random(n) * 0.999
        return train[np.argsort(key, kind="stable")]
    raise SystemExit("unknown way " + way)


def file(way, C):
    return os.path.join(RUNS, "many_%s%d.pkl" % ("" if way == "near" else way + "_", C))


def score(way, C):
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts)
    t0 = time.process_time()
    cache = os.path.join(D.DATA, "kinds_%s_%d_%d.npy" % (way, len(train), C))
    if os.path.exists(cache):
        kind = np.load(cache)
    else:
        kind, _, info = K.learn(reordered(train, starts, words, way), words, C=C, log=lambda *a: None)
        np.save(cache, kind)
    t1 = time.process_time()
    model = F.Fold(train, words, C=C, rules=None, log=lambda *a: None, kind=kind)
    cpu = time.process_time() - t0
    import importlib
    M = importlib.import_module("many")
    res = {"C": C, "way": way, "kinds": model.C, "cpu_seconds": cpu, "wall_seconds": model.seconds, "held": M.held_logs(model, held), "pairs": {}}
    for name, pairs in D.blimp_pairs("dev").items():
        res["pairs"][name] = [(model.score_words(["."] + g), model.score_words(["."] + b)) for g, b in pairs]
    own = np.mean([np.mean([g.sum() > b.sum() for g, b in v]) for v in res["pairs"].values()])
    wid = {w: i for i, w in enumerate(words)}
    same = lambda a, b: "one kind" if model.kind[wid[a]] == model.kind[wid[b]] else "two kinds"
    print("%s, %d kinds: sorted in %.0f s, built in %.0f s of processor time | %.4f bits per word | open half %.4f | herself/themselves %s, herself/himself %s, ever/often %s, only/even %s" % (
        way, model.C, t1 - t0, cpu, -res["held"].mean(), own, same("herself", "themselves"), same("herself", "himself"), same("ever", "often"), same("only", "even")), flush=True)
    pickle.dump(res, open(file(way, C), "wb"))


def combine(names, quiet=False):
    rs = [pickle.load(open(file(*((n.split(":")[0], int(n.split(":")[1])))), "rb")) for n in names]
    fam = {}
    for name in rs[0]["pairs"]:
        m_ok = p_ok = 0
        n = len(rs[0]["pairs"][name])
        for i in range(n):
            g = np.array([r["pairs"][name][i][0] for r in rs]); b = np.array([r["pairs"][name][i][1] for r in rs])
            m_ok += np.log2(np.exp2(g).mean(0)).sum() > np.log2(np.exp2(b).mean(0)).sum()
            p_ok += g.mean(0).sum() > b.mean(0).sum()
        fam[name] = (m_ok / n, p_ok / n)
    h = np.array([r["held"] for r in rs])
    bits = -np.log2(np.exp2(h).mean(0)).mean()
    mix = float(np.mean([v[0] for v in fam.values()])); prod = float(np.mean([v[1] for v in fam.values()]))
    if not quiet:
        print("%-62s mixture %.2f | product %.2f | %.4f bits per word" % ("+".join(names), 100 * mix, 100 * prod, bits), flush=True)
    return mix, prod, float(bits), fam


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if sys.argv[1] == "score":
        score(sys.argv[2], int(sys.argv[3]))
    else:
        names = sys.argv[2:]
        print("each alone:")
        for n in names:
            combine([n])
        print("together, added in the order given:")
        out = []
        for k in range(2, len(names) + 1):
            mix, prod, bits, fam = combine(names[:k])
            out.append({"counters": names[:k], "mixture": mix, "product": prod, "bits": bits})
        base = combine(names[:3], quiet=True)[3]; last = combine(names, quiet=True)[3]
        print("families that moved by 3 points or more from the first three to all:")
        for name in sorted(base, key=lambda x: base[x][0] - last[x][0]):
            if abs(last[name][0] - base[name][0]) >= 0.03:
                print("  %-50s %5.1f -> %5.1f" % (name[:50], 100 * base[name][0], 100 * last[name][0]))
        json.dump({"steps": out, "families": {k: {"three": base[k][0], "all": last[k][0]} for k in base}},
                  open(os.path.join(RUNS, "lenses_%dcounters.json" % len(names)), "w"), indent=1)
