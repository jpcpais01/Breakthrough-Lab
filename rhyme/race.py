"""Run one contestant through the stream and the exams.

    python race.py kn --words 1000000 --half dev
    python race.py rhyme --words 1000000 --half dev --set use_same=0 use_seat=0 --tag nosame
"""
import os
import sys
import json
import time
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exam


def build(name, vocab, n, sets):
    cap = n + 8192
    if name == "kn":
        from kn import KN
        bits = max(18, int(np.ceil(np.log2(4.2 * n))))
        return KN(vocab, cap, bits=bits)
    if name == "rhyme":
        import rhyme
        return rhyme.make(vocab, cap, n, sets)
    if name == "rhyme0":
        import rhyme0
        par = rhyme0.default_params()
        for k, v in sets.items():
            par[getattr(rhyme0, "P_" + k.upper())] = v
        hb = max(18, int(np.ceil(np.log2(5.0 * n))))
        return rhyme0.Rhyme(vocab, cap, hbits=hb, sbits=max(16, hb - 1), params=par)
    raise SystemExit("unknown contestant " + name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--stage", default="A")
    ap.add_argument("--words", type=int, default=1_000_000)
    ap.add_argument("--half", default="dev", choices=("dev", "test", "both", "none"))
    ap.add_argument("--limit", type=int, default=None, help="pairs per BLiMP paradigm")
    ap.add_argument("--set", nargs="*", default=[], help="name=value settings of the contestant")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-probes", action="store_true")
    a = ap.parse_args()

    sets = {}
    for kv in a.set:
        k, v = kv.split("=")
        sets[k] = float(v)
    sym, starts, itos = exam.base_stream(a.stage)
    stoi = {w: i for i, w in enumerate(itos)}
    stream = exam.make_stream(sym, starts, stoi, a.words)
    del sym
    model = build(a.model, len(itos), len(stream), sets)
    name = a.model + ("_" + a.tag if a.tag else "") + "_%s_%dk" % (a.stage, a.words // 1000)
    res = {"model": a.model, "tag": a.tag, "stage": a.stage, "words": int(len(stream)), "set": sets}

    t0 = time.time()
    lps = []
    step = 250_000
    for s in range(0, len(stream), step):
        lps.append(model.read(stream[s:s + step]))
        done = min(len(stream), s + step)
        print("  read %9d words, %.0f s, last block %.3f bits/word" % (done, time.time() - t0, -lps[-1].mean()), flush=True)
    lp = np.concatenate(lps)
    res["read_seconds"] = time.time() - t0
    res["curve"] = exam.curve(lp)
    print("curve:", json.dumps(res["curve"]), flush=True)
    if hasattr(model, "report"):
        res["report"] = model.report(itos)
        print(json.dumps(res["report"], indent=1)[:3000], flush=True)

    if not a.no_probes:
        t0 = time.time()
        res["number"] = exam.number_probe(model, stream, itos, stoi)
        print("number probe %.3f | " % res["number"]["MEAN"] + " | ".join(
            "%s: det %.2f verb %.2f" % (k, v["det"], v["verb"]) for k, v in res["number"].items() if k != "MEAN"), flush=True)
        res["binding"] = exam.binding(model, stoi)
        res["told_once"] = exam.told_once(model, stoi)
        print("binding %.3f %s | told once %.3f | %.0f s" % (res["binding"]["mean"], res["binding"]["by_template"],
                                                           res["told_once"], time.time() - t0), flush=True)
    for half in {"dev": ("dev",), "test": ("test",), "both": ("dev", "test"), "none": ()}[a.half]:
        t0 = time.time()
        b = exam.blimp(model, stoi, half, a.limit)
        res["blimp_" + half] = b
        res["blimp_seconds"] = time.time() - t0
        print("BLiMP %s mean %.4f (%.0f s)" % (half, b["MEAN"], time.time() - t0), flush=True)

    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "runs", name + ".json"), "w"), indent=1)
    np.save(os.path.join(HERE, "runs", name + "_lp.npy"), lp.astype(np.float32))
    print("saved runs/%s.json" % name)


if __name__ == "__main__":
    main()
