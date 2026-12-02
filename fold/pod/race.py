"""The race on one pod: the fast counter (fast.py: the card and all the cores) and the transformer
(gpt.py: the card), one after the other on the same machine, cost = price of the pod times each
side's minutes. Rules: ../RACE.md.

    python pod/race.py            # every stage keeps its result under runs/race/ and is skipped when it is there

Sizes for a test on a small machine: RACE_A_WORDS, RACE_B_WORDS, RACE_BUDGETS (minutes, commas),
RACE_ALLOW_CPU=1 (train the transformer without a card), RACE_PRICE (dollars per hour).
"""
import os
import sys
import json
import math
import time
import threading                                  # (say() may be called from helpers)
import subprocess

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(HERE, "runs", "race")
PY = sys.executable
KINDS = [400, 200, 300]                                  # the three counters, in the order fixed on 2026-12-02
A_WORDS = int(os.environ.get("RACE_A_WORDS", "30000000"))
B_WORDS = int(os.environ.get("RACE_B_WORDS", "0"))       # 0 = the largest of 100M, 60M that the memory holds
BUDGETS = [float(x) for x in os.environ.get("RACE_BUDGETS", "0.2,0.5,1,4,16").split(",")]
STAGES = os.environ.get("RACE_STAGES", "all")            # "gpt" = the transformer only, "count" = counting only
EXTRA = float(os.environ.get("RACE_EXTRA_BUDGET", "32")) # run only if counting is ahead of the longest budget
PRICE = float(os.environ.get("RACE_PRICE", "1.38"))
SEEDS = [int(x) for x in os.environ.get("RACE_SEEDS", "1,2").split(",") if x]     # point A again with other first guesses
LOCK = threading.Lock()


def say(*a):
    with LOCK:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(name):
    p = os.path.join(RUN, name)
    return json.load(open(p)) if os.path.exists(p) else None


def save(name, obj):
    json.dump(obj, open(os.path.join(RUN, name + ".part"), "w"), indent=1)
    os.replace(os.path.join(RUN, name + ".part"), os.path.join(RUN, name))


def run(cmd, env=None, log="out.txt"):
    """Run in fold/, output appended to runs/race/<log>. Returns (ok, seconds by the clock)."""
    t0 = time.time()
    with open(os.path.join(RUN, log), "a") as f:
        f.write("\n$ %s\n" % " ".join(cmd))
        f.flush()
        r = subprocess.run(cmd, cwd=HERE, env=dict(os.environ, **(env or {})), stdout=f, stderr=subprocess.STDOUT)
    return r.returncode == 0, time.time() - t0


def ram_gb():
    total = 0.0
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal"):
            total = int(line.split()[1]) / 1e6
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(p).read().strip()
            if v.isdigit() and int(v) / 1e9 < total:
                total = int(v) / 1e9
        except OSError:
            pass
    return total


def need_gb(n):
    """Memory of the fast counter on n words: the exact-word table, one counter's own tables
    (they are made and scored one at a time), the text, and room to work."""
    return n * (2.4 * 29 + 2.2 * 25 + 1.8 * 29 + 60) / 1e9 + 4.0


def card():
    try:
        import torch
        if torch.cuda.is_available():
            x = torch.randn(64, 64, device="cuda")
            float((x @ x).sum())
            return torch.cuda.get_device_name(0)
    except Exception as e:                                # noqa: BLE001
        say("graphics card not usable:", type(e).__name__, str(e)[:200])
    return None


# ---------------------------------------------------------------- stages

def stage_text(info):
    done = load("text.json")
    if done:
        return done
    out = {}
    ok, out["fetch_seconds"] = run([PY, "../rhyme/get_data.py", "big"], log="text.txt")
    assert ok, "fetching the first text failed: see runs/race/text.txt"
    ok, out["big_seconds"] = run([PY, "data.py"], env={"FOLD_STREAM": "big"}, log="text.txt")
    assert ok, "building the 44.6M-word stream failed: see runs/race/text.txt"
    say("text: the 44.6M words of this afternoon are ready (%.0f s)" % (out["fetch_seconds"] + out["big_seconds"]))
    b = B_WORDS
    if b == 0:
        room = 0.9 * info["ram_gb"]
        b = next((n for n in (100_000_000, 60_000_000) if need_gb(n) <= room), 0)
    out["b_words"] = b
    if b:
        ok, out["pod_seconds"] = run([PY, "data.py"], env={"FOLD_STREAM": "pod", "FOLD_POD_WORDS": str(b)}, log="text.txt")
        if not ok:
            say("text: fetching Wikipedia FAILED (see runs/race/text.txt). Point B is left out; the transformer reads the 44.6M words.")
            out["b_words"] = 0
            out["pod_failed"] = True
        else:
            say("text: %dM words with Wikipedia are ready (%.0f s)" % (b // 1_000_000, out["pod_seconds"]))
    else:
        say("text: %.0f GB of memory do not hold a counter on 60M words; point B is left out" % info["ram_gb"])
    save("text.json", out)
    return out


def counting(name, stream, words, info, seed=0):
    """Three counters on `words` words of `stream`, made by fast.py with the whole pod."""
    tag = "race%s%s" % (name, "" if seed == 0 else "_s%d" % seed)
    done = load("count_%s.json" % tag[4:])
    if done:
        return done
    env = {"FOLD_STREAM": stream, "FAST_SEED": str(seed)}
    if stream == "pod":
        env["FOLD_POD_WORDS"] = str(words)
    say("counting %s: %d words, three counters%s" % (name, words, "" if seed == 0 else ", first guess %d" % seed))
    ok, wall = run([PY, "fast.py", "run", str(words), ",".join(str(c) for c in KINDS), tag], env=env, log="count_%s.txt" % tag[4:])
    path = os.path.join(HERE, "runs", "fast_%s.json" % tag)
    if not ok or not os.path.exists(path):
        say("counting %s FAILED: see runs/race/count_%s.txt" % (name, tag[4:]))
        return None
    r = json.load(open(path))
    out = {"name": name, "words": r["words"], "stream": stream, "seed": seed, "minutes": r["seconds"] / 60,
           "exam": r["exam_together"][-1]["MEAN"], "bits": r["bits_together"][-1],
           "alone": {str(c): {"exam": r["exam"][str(c)]["MEAN"], "bits": r["bits"][str(c)]} for c in KINDS},
           "seconds": {"exact words": r["seconds_words"], "neighbours": r["seconds_company"],
                       "sorting into kinds": sum(r["seconds_kinds"]), "counting with kinds": sum(r["seconds_tables"])},
           "card_gb": r["card_gb"], "device": r["device"], "cores": r["cores"], "clock_minutes_with_exam": wall / 60}
    save("count_%s.json" % tag[4:], out)
    say("counting %s: exam %.4f in %.2f minutes (%.0f s)" % (name, out["exam"], out["minutes"], r["seconds"]))
    return out


def transformer(minutes, stream, words, info):
    tag = "race%g" % minutes
    path = os.path.join(HERE, "runs", "gpt_%s.json" % tag)
    done = load("gpt_%g.json" % minutes)
    if done:
        return done
    cmd = [PY, "gpt.py", "train", "--minutes", "%g" % minutes, "--batch", "128", "--tag", tag, "--threads", "2"]
    if words:
        cmd += ["--words", str(words)]
    if minutes >= 16:
        cmd += ["--exam_at"] + ["%g" % (minutes / 8), "%g" % (minutes / 2)]
    env = {"FOLD_STREAM": stream}
    if stream == "pod":
        env["FOLD_POD_WORDS"] = str(words)
    say("transformer: %g minutes of training on %s" % (minutes, info["card"] or "the processor (test only)"))
    ok, wall = run(cmd, env=env, log="gpt_%g.txt" % minutes)
    if not ok or not os.path.exists(path):
        say("transformer %g minutes FAILED: see runs/race/gpt_%g.txt" % (minutes, minutes))
        return None
    log = json.load(open(path))
    if "blimp_dev" not in log or not isinstance(log["blimp_dev"], dict):
        say("transformer %g minutes did not finish: see runs/race/gpt_%g.txt" % (minutes, minutes))
        return None
    out = {"budget": minutes, "minutes": log["minutes"], "exam": log["blimp_dev"]["MEAN"], "device": log.get("device"),
           "bits": log["held_bits_per_word"], "steps": log["planned_steps"],
           "passes": log["points"][-1]["passes"] if log["points"] else None,
           "on_the_way": [(p["minutes"], p["blimp_dev"]) for p in log["points"] if "blimp_dev" in p],
           "clock_minutes_with_exam": wall / 60}
    save("gpt_%g.json" % minutes, out)
    say("transformer: %g minutes -> exam %.4f (%.1f passes over the text)" % (minutes, out["exam"], out["passes"] or 0))
    return out


# ---------------------------------------------------------------- the table

def at(curve, minutes):
    """The transformer's score at `minutes`: straight lines between its points on a log scale of time.
    Before its first point a coin flip; after its last point, the last point (flagged by the caller)."""
    if not curve:
        return None
    if minutes <= curve[0][0]:
        return 0.5 if minutes < curve[0][0] else curve[0][1]
    for (m0, s0), (m1, s1) in zip(curve, curve[1:]):
        if minutes <= m1:
            f = (math.log(minutes) - math.log(m0)) / (math.log(m1) - math.log(m0))
            return s0 + f * (s1 - s0)
    return curve[-1][1]


def report(info, text, A, B, gpts, again=()):
    gpts = sorted([g for g in gpts if g], key=lambda g: g["minutes"])
    curve = [(g["minutes"], g["exam"]) for g in gpts]
    L = ["# The race on one pod (rules: fold/RACE.md)", "",
         "Pod: %s, %d processor cores, %.0f GB of memory, $%.2f an hour. Scores: open half of the exam, one run each."
         % (info["card"] or "no graphics card", info["cores"], info["ram_gb"], PRICE), ""]
    if text:
        L += ["Text, shared by both sides: %.1f minutes to fetch and cut into words." % (
            (text.get("fetch_seconds", 0) + text.get("big_seconds", 0) + text.get("pod_seconds", 0)) / 60), ""]
    L += ["| transformer, minutes of training | exam | cost | passes over the text |", "|---|---|---|---|"]
    for g in gpts:
        L.append("| %.1f | %.2f | $%.3f | %.1f |" % (g["minutes"], 100 * g["exam"], g["minutes"] / 60 * PRICE, g["passes"] or 0))
    if not gpts:
        L.append("| not run yet | | | |")
    L += ["", "| counting, three counters | words | exam | minutes | cost | transformer at the same minutes | bits per word |",
          "|---|---|---|---|---|---|---|"]
    verdict = []
    for c in (A, B):
        if not c:
            continue
        t = at(curve, c["minutes"])
        late = bool(curve) and c["minutes"] > curve[-1][0]
        L.append("| point %s | %dM | %.2f | %.2f | $%.3f | %s | %.3f |" % (
            c["name"], round(c["words"] / 1e6), 100 * c["exam"], c["minutes"], c["minutes"] / 60 * PRICE,
            "not run yet" if t is None else ("%.2f%s" % (100 * t, " (its longest run, %.1f minutes)" % curve[-1][0] if late else "")), c["bits"]))
        if t is not None:
            verdict.append((c["name"], c["exam"] - t))
    L.append("")
    for c in (A, B):
        if c:
            L.append("Point %s, each counter alone: %s. Seconds: %s. Card memory %.1f GB." % (c["name"], ", ".join(
                "%s kinds %.2f" % (k, 100 * v["exam"]) for k, v in c["alone"].items()),
                ", ".join("%s %.0f" % (k, v) for k, v in c["seconds"].items()), c["card_gb"]))
    again = [c for c in again if c]
    if again and A:
        L.append("Point A again with other first guesses of the sorting: %s (the run above: %.2f)." % (
            ", ".join("%.2f in %.2f minutes" % (100 * c["exam"], c["minutes"]) for c in again), 100 * A["exam"]))
    L.append("")
    if verdict:
        ahead = [n for n, d in verdict if d > 0]
        L.append("Line 1 (counting holds on the pod): " + (
            "AHEAD at every point measured" if len(ahead) == len(verdict) else
            ("BEHIND at every point measured" if not ahead else "ahead at point %s only" % ", ".join(ahead)))
            + " (" + ", ".join("point %s by %+.2f" % (n, 100 * d) for n, d in verdict) + ").")
    if B and B["words"] >= 90_000_000:
        e = 100 * B["exam"]
        L.append("Line 2 (the slope holds, 100M words): %.2f, %s." % (e, "text still pays (62.5 or more)" if e >= 62.5 else (
            "it has levelled off (under 61.75)" if e < 61.75 else "still rising, more slowly (between 61.75 and 62.5)")))
    elif B:
        L.append("Line 2 was written for 100M words; this pod's memory held %dM, so it is not judged." % round(B["words"] / 1e6))
    open(os.path.join(RUN, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    save("results.json", {"info": info, "text": text, "A": A, "B": B, "again": again, "transformer": gpts, "price": PRICE})


def main():
    os.makedirs(RUN, exist_ok=True)
    sys.path.insert(0, HERE)
    import fast
    info = load("info.json") or {"card": card(), "cores": fast.cores(), "ram_gb": ram_gb()}
    save("info.json", info)
    say("pod: %s, %d cores, %.0f GB of memory" % (info["card"] or "NO graphics card", info["cores"], info["ram_gb"]))
    if not info["card"] and not os.environ.get("RACE_ALLOW_CPU"):
        say("STOPPED: PyTorch cannot use a graphics card here. Paste this line back to Claude.")
        return 1
    text = stage_text(info)
    res = {"A": load("count_A.json"), "B": load("count_B.json"), "gpt": [], "again": []}
    b = text["b_words"]
    stream, words = ("pod", b) if b else ("big", None)
    # the transformer first: its runs do not depend on the counter
    for m in BUDGETS:
        g = transformer(m, stream, words, info) if STAGES in ("all", "gpt") else load("gpt_%g.json" % m)
        res["gpt"].append(g)
        report(info, text, res["A"], res["B"], res["gpt"])
    if STAGES == "gpt":
        say("DONE with the transformer. Counting has not run in this call. The table is in runs/race/RESULTS.md")
        return 0
    # the first run compiles the numba functions; that is not counting, so it happens before the clock
    if not os.path.exists(os.path.join(RUN, "warm.done")):
        run([PY, "fast.py", "run", "1000000", ",".join(str(c) for c in KINDS), "warm"], env={"FOLD_STREAM": "big"}, log="warm.txt")
        open(os.path.join(RUN, "warm.done"), "w").write("done\n")
    res["A"] = counting("A", "big", A_WORDS, info)
    report(info, text, res["A"], None, res["gpt"])
    if b:
        res["B"] = counting("B", "pod", b, info)
        report(info, text, res["A"], res["B"], res["gpt"])
    done = [g for g in res["gpt"] if g]
    best = max((c["exam"] for c in (res["A"], res["B"]) if c), default=0.0)
    longest = max((c["minutes"] for c in (res["A"], res["B"]) if c), default=0.0)
    if STAGES == "all" and done and EXTRA > 0 and best > max(g["exam"] for g in done) and longest > max(g["minutes"] for g in done):
        say("counting is ahead of the longest transformer run and took longer than it: one more run of %g minutes" % EXTRA)
        res["gpt"].append(transformer(EXTRA, stream, words, info))
    for seed in SEEDS:                                    # how much the exam moves with the sorting's first guess
        res["again"].append(counting("A", "big", A_WORDS, info, seed=seed))
        report(info, text, res["A"], res["B"], res["gpt"], res["again"])
    report(info, text, res["A"], res["B"], res["gpt"], res["again"])
    say("DONE. The table is in runs/race/RESULTS.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
