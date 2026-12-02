"""What does it cost to forget runs that were seen once?

    python tests/forget.py score 400        # build the counter once, score it under every variant
    python tests/forget.py combine          # the three race counters mixed, per variant

A once-seen run gives its whole count to the shorter run (the first Kneser-Ney discount of
that length is 1: rhyme/kn.py::_discounts, switched by column 5 of the counts of counts), which
is what a table without that entry would say. Rules and line: DEVLOG.md, "Forgetting runs seen once".
"""
import sys, os, time, pickle, json
import numpy as np
from numba import njit
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D, fold as F, chain as CH
import kn

RUNS = os.path.join(F.HERE, "runs")
ORDER = kn.ORDER
ZERO = np.uint64(0)
# name: (exact-word orders that forget, kind levels that forget)
VARIANTS = (("A", (), ()), ("B", (5,), ()), ("C", (4, 5), ()), ("D", (3, 4, 5), ()), ("E", (3, 4, 5), (4, 5)))
COUNTERS = (400, 200, 300)


@njit(cache=True)
def needed_words(keys, cnt, gkeys, gsum, g1, sym, kind, lowest, need, gneed, per):
    """Mark the entries a table that forgets once-seen runs of `lowest` words and more must keep.
    per[n, 0] = runs of n words in the table now, per[n, 1] = kept as a count, per[n, 2] = kept in all
    (also as a context of a longer kept run); per[n, 3], per[n, 4] = the same for the sums by kind."""
    seen = np.zeros(keys.shape[0], dtype=np.uint8)
    gseen = np.zeros(gkeys.shape[0], dtype=np.uint8)
    for i in range(len(sym)):
        top = min(ORDER, i + 1)
        k = kind[sym[i]]
        for n in range(1, top + 1):
            slot = kn.find(keys, kn.gram_key(sym, i, n))
            if keys[slot] == ZERO:
                continue
            if seen[slot] == 0:
                seen[slot] = n
                per[n, 0] += 1
            keep = n < lowest or cnt[slot] >= 2
            if keep and (need[slot] & 1) == 0:
                need[slot] |= 1
                per[n, 1] += 1
            if keep:
                for m in range(1, n):
                    cs = kn.find(keys, kn.gram_key(sym, i - 1, m))
                    need[cs] |= 2
            if n > 1:
                gs = kn.find(gkeys, F.mix(kn.gram_key(sym, i - 1, n - 1), k))
                if gkeys[gs] != ZERO:
                    if gseen[gs] == 0:
                        gseen[gs] = 1
                        per[n, 3] += 1
                    if (n < lowest or gsum[gs] > g1[gs]) and gneed[gs] == 0:
                        gneed[gs] = 1
                        per[n, 4] += 1
    for s in range(keys.shape[0]):
        if need[s] != 0:
            per[seen[s], 2] += 1


def sizes(model, train, lowest):
    need = np.zeros(model.W.keys.shape[0], dtype=np.uint8)
    gneed = np.zeros(model.gkeys.shape[0], dtype=np.uint8)
    per = np.zeros((ORDER + 1, 5), dtype=np.int64)
    needed_words(model.W.keys, model.W.cnt, model.gkeys, model.gsum, model.g1, train, model.kind, lowest, need, gneed, per)
    return per


def kind_sizes(model, levels):
    """Entries of the kinds' table: all, and those a table that forgets once-seen runs at `levels`
    must keep (counted twice or more, or a context that still has such a follower). An estimate:
    the table does not say which level an entry is from, so the count comes from the counts of counts."""
    K = model.K
    used = K.keys != 0
    is_ctx = used & (K.tot > 0)
    is_run = used & (K.cnt > 0)
    once = int(sum(model.knk[0][l, 1] for l in levels))
    ctx_all_once = int((is_ctx & (K.tot == K.n1)).sum()) if levels else 0
    return int(used.sum()), int(used.sum()) - once - (ctx_all_once if levels else 0), int(is_run.sum()), int(is_ctx.sum())


def score(C):
    fsym, starts, words = D.full_stream()
    train, held = D.split(fsym, starts)
    import many as M
    t0 = time.process_time()
    model = F.Fold(train, words, C=C, rules=None, log=lambda *a: None)
    built = time.process_time() - t0
    res = {"C": C, "kinds": model.C, "built_seconds": built, "variants": {}}
    for name, worders, klevels in VARIANTS:
        model.W.nk[:, 5] = 0
        model.knk[:, :, 5] = 0
        for n in worders:
            model.W.nk[n, 5] = 1
        for l in klevels:
            model.knk[0, l, 5] = 1
        t1 = time.process_time()
        v = {"held": M.held_logs(model, held), "pairs": {}}
        for fam, pairs in D.blimp_pairs("dev").items():
            v["pairs"][fam] = [(model.score_words(["."] + g), model.score_words(["."] + b)) for g, b in pairs]
        own = float(np.mean([np.mean([g.sum() > b.sum() for g, b in p]) for p in v["pairs"].values()]))
        per = sizes(model, train, min(worders) if worders else ORDER + 1)
        v["per"] = per.tolist()
        v["kind_table"] = kind_sizes(model, klevels)
        res["variants"][name] = v
        print("%d kinds, %s: open half %.2f | %.4f bits per word | word table %d of %d entries kept (%.0f%%), sums by kind %d of %d | kinds' table %d of %d | scored in %.0f s" % (
            model.C, name, 100 * own, -v["held"].mean(), per[:, 2].sum(), per[:, 0].sum(), 100.0 * per[:, 2].sum() / per[:, 0].sum(),
            per[:, 4].sum(), per[:, 3].sum(), v["kind_table"][1], v["kind_table"][0], time.process_time() - t1), flush=True)
    model.W.nk[:, 5] = 0
    model.knk[:, :, 5] = 0
    pickle.dump(res, open(os.path.join(RUNS, "forget_%d.pkl" % C), "wb"))


def combine():
    rs = [pickle.load(open(os.path.join(RUNS, "forget_%d.pkl" % C), "rb")) for C in COUNTERS]
    out = {}
    base = None
    for name, worders, klevels in VARIANTS:
        vs = [r["variants"][name] for r in rs]
        fam = {}
        for f in vs[0]["pairs"]:
            ok = 0
            for i in range(len(vs[0]["pairs"][f])):
                g = np.array([v["pairs"][f][i][0] for v in vs]); b = np.array([v["pairs"][f][i][1] for v in vs])
                ok += np.log2(np.exp2(g).mean(0)).sum() > np.log2(np.exp2(b).mean(0)).sum()
            fam[f] = ok / len(vs[0]["pairs"][f])
        mix = 100 * float(np.mean(list(fam.values())))
        bits = float(-np.log2(np.exp2(np.array([v["held"] for v in vs])).mean(0)).mean())
        per = np.array(vs[0]["per"])
        words_kept = int(per[:, 2].sum()); words_all = int(per[:, 0].sum())
        sums_kept = sum(int(np.array(v["per"])[:, 4].sum()) for v in vs); sums_all = sum(int(np.array(v["per"])[:, 3].sum()) for v in vs)
        k_kept = sum(v["kind_table"][1] for v in vs); k_all = sum(v["kind_table"][0] for v in vs)
        total_kept = words_kept + sums_kept + k_kept; total_all = words_all + sums_all + k_all
        if base is None:
            base = (mix, bits, fam)
        moved = sorted(((100 * (fam[f] - base[2][f]), f) for f in fam), key=lambda t: t[0])
        out[name] = {"open_half": mix, "bits": bits, "word_entries": [words_kept, words_all], "sum_entries": [sums_kept, sums_all],
                     "kind_entries": [k_kept, k_all], "all_entries": [total_kept, total_all], "families": fam}
        print("%s: three counters mixed %.2f (%+.2f) | %.4f bits per word (%+.4f) | entries kept: word table %.1fM of %.1fM, sums by kind %.1fM of %.1fM, kinds' tables %.1fM of %.1fM | all %.1fM of %.1fM (%.0f%%)" % (
            name, mix, mix - base[0], bits, bits - base[1], words_kept / 1e6, words_all / 1e6, sums_kept / 1e6, sums_all / 1e6,
            k_kept / 1e6, k_all / 1e6, total_kept / 1e6, total_all / 1e6, 100.0 * total_kept / total_all), flush=True)
        if name != "A":
            print("   most lost: " + ", ".join("%s %+.1f" % (f, d) for d, f in moved[:4]) + " | most gained: " + ", ".join("%s %+.1f" % (f, d) for d, f in moved[-3:]))
    json.dump(out, open(os.path.join(RUNS, "forget_3counters.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(int(sys.argv[2]))
    else:
        combine()
