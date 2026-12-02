"""The counter and the transformer together on the exam (rules: ../RACE.md, "The pair").

A sentence's score is the sum of the two models' log-probabilities of it, no weights. The
pair costs the minutes of both. It is compared with the transformer alone at the same total
minutes (read off its finished runs as in line 1; beyond its longest run, the slope of its
last two runs is carried on).

    python pod/pair.py      # needs the race's transformers (runs/gpt_race*.pt); counts again (about a minute)

Sizes for a test on a small machine: PAIR_STREAM, PAIR_A_WORDS, PAIR_B_WORDS, PAIR_BUDGETS.
"""
import os
import sys
import json
import math
import subprocess

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STREAM = os.environ.get("PAIR_STREAM", "pod")                 # the text the transformers were trained on
A_WORDS = int(os.environ.get("PAIR_A_WORDS", "30000000"))
B_WORDS = int(os.environ.get("PAIR_B_WORDS", "100000000"))
BUDGETS = [float(x) for x in os.environ.get("PAIR_BUDGETS", "0.2,0.5,1,4,16").split(",")]
os.environ["FOLD_STREAM"] = STREAM
if STREAM == "pod":
    os.environ["FOLD_POD_WORDS"] = str(B_WORDS)
sys.path.insert(0, HERE)
import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402
import data as D                                              # noqa: E402
import gpt as G                                               # noqa: E402
import fast as FA                                             # noqa: E402

RUN = os.path.join(HERE, "runs")
KINDS = "400,200,300"


def count(tag, stream, words):
    """Three counters by fast.py; returns its result and log2 P of every exam sentence."""
    env = dict(os.environ, FOLD_STREAM=stream)
    if stream == "pod":
        env["FOLD_POD_WORDS"] = str(words)
    subprocess.run([sys.executable, "fast.py", "run", str(words), KINDS, tag], cwd=HERE, env=env, check=True)
    return json.load(open(os.path.join(RUN, "fast_%s.json" % tag))), np.load(os.path.join(RUN, "fast_%s_exam.npy" % tag))


def exam(tot, names, sizes):
    """Share of pairs where the good sentence scores higher (ties are wrong): mean over paradigms, and each."""
    ok = tot[0::2] > tot[1::2]
    res, at = {}, 0
    for name, n in zip(names, sizes):
        res[name] = float(ok[at:at + n].mean())
        at += n
    return float(np.mean([res[x] for x in names])), res


def alone(curve, minutes):
    """The transformer's score at `minutes`, off its finished runs (log scale of time)."""
    if minutes <= curve[0][0]:
        return 0.5 if minutes < curve[0][0] else curve[0][1]
    if len(curve) == 1:
        return curve[0][1]
    pts = list(zip(curve, curve[1:]))
    for (m0, s0), (m1, s1) in pts:
        if minutes <= m1:
            break
    f = (math.log(minutes) - math.log(m0)) / (math.log(m1) - math.log(m0))     # past the last run: the last slope goes on
    return s0 + f * (s1 - s0)


def main():
    names, sizes, _, _ = FA.exam_text("dev")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out = {"transformer": [], "counting": {}}
    # the transformers of the race, as saved at the end of their training
    tok = G.Tokenizer_from(os.path.join(D.DATA, "bpe%d.json" % G.BPE_VOCAB))
    tt = {}
    for m in BUDGETS:
        log = json.load(open(os.path.join(RUN, "gpt_race%g.json" % m)))
        a = log["args"]
        model = G.GPT(tok.get_vocab_size(), a["d"], a["layers"], a["heads"], a["ctx"], a["drop"]).to(dev)
        model.load_state_dict(torch.load(os.path.join(RUN, "gpt_race%g.pt" % m), map_location=dev))
        model.eval()
        res, tot = G.blimp_fast(model, tok, "dev", sentences=True)
        tt[m] = (log["minutes"], tot)
        print("transformer, %.2f minutes: exam %.4f (in the race: %.4f)" % (log["minutes"], exam(tot, names, sizes)[0], log["blimp_dev"]["MEAN"]), flush=True)
        out["transformer"].append({"budget": m, "minutes": log["minutes"], "exam": exam(tot, names, sizes)[0], "exam_in_race": log["blimp_dev"]["MEAN"]})
        del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    curve = sorted((v[0], exam(v[1], names, sizes)[0]) for v in tt.values())
    # the counters, made again
    cc = {}
    for name, stream, words in (("A", "big", A_WORDS), ("B", STREAM, B_WORDS)):
        r, tot = count("pair" + name, stream, words)
        cc[name] = (r["seconds"] / 60, tot)
        out["counting"][name] = {"words": r["words"], "minutes": r["seconds"] / 60, "exam": exam(tot, names, sizes)[0]}
        print("counting %s: %d words, %.2f minutes, exam %.4f" % (name, r["words"], r["seconds"] / 60, exam(tot, names, sizes)[0]), flush=True)
    # together
    L = ["# The pair: counter and transformer score the exam together (rules: fold/RACE.md)", "",
         "A sentence's score is the sum of the two log-probabilities, no weights. Open half of the exam.", "",
         "| transformer, minutes | alone | with counter | pair | total minutes | transformer alone at the total minutes | pair ahead by | counter's score counted half / twice |",
         "|---|---|---|---|---|---|---|---|"]
    out["pairs"] = []
    for m in BUDGETS:
        mt, t = tt[m]
        for name in ("A", "B"):
            mc, c = cc[name]
            s, each = exam(t + c, names, sizes)
            ref = alone(curve, mt + mc)
            half, twice = exam(t + 0.5 * c, names, sizes)[0], exam(t + 2.0 * c, names, sizes)[0]
            L.append("| %.2f | %.2f | %s (%dM words, %.2f) | %.2f | %.2f | %.2f%s | %+.2f | %.2f / %.2f |" % (
                mt, 100 * exam(t, names, sizes)[0], name, round(out["counting"][name]["words"] / 1e6), 100 * out["counting"][name]["exam"],
                100 * s, mt + mc, 100 * ref, " (past its longest run)" if mt + mc > curve[-1][0] else "", 100 * (s - ref), 100 * half, 100 * twice))
            out["pairs"].append({"budget": m, "transformer_minutes": mt, "counter": name, "counter_minutes": mc, "exam": s,
                                 "alone_at_total": ref, "ahead": s - ref, "half": half, "twice": twice, "each": each})
    L.append("")
    long = [p for p in out["pairs"] if p["counter"] == "B" and p["budget"] in sorted(BUDGETS)[-2:]]
    if len(long) == 2:
        d = [100 * p["ahead"] for p in long]
        L.append("The line (pair with counter B at the transformer's two longest runs): %+.2f and %+.2f. %s" % (d[0], d[1], (
            "The pair pays at the long end (1.0 or more at both)." if min(d) >= 1.0 else
            ("Counting adds nothing to a trained transformer (under 0.3 at both)." if max(d) < 0.3 else "Between the two marks."))))
    os.makedirs(os.path.join(RUN, "race"), exist_ok=True)
    open(os.path.join(RUN, "race", "PAIR.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(RUN, "race", "pair.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
