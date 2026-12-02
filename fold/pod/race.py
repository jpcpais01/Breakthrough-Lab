"""The race on one pod: counting on the processor cores, the transformer on the graphics card,
same machine, cost = price of the pod times each side's minutes. Rules: ../RACE.md.

    python pod/race.py            # every stage keeps its result under runs/race/ and is skipped when it is there

Sizes for a test on a small machine: RACE_A_WORDS, RACE_B_WORDS, RACE_BUDGETS (minutes, commas),
RACE_ALLOW_CPU=1 (train the transformer without a card), RACE_PRICE (dollars per hour).
"""
import os
import sys
import json
import math
import time
import threading
import subprocess

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(HERE, "runs", "race")
PY = sys.executable
KINDS = [400, 200, 300]                                  # the three counters, in the order fixed on 2026-12-02
A_WORDS = int(os.environ.get("RACE_A_WORDS", "30000000"))
B_WORDS = int(os.environ.get("RACE_B_WORDS", "0"))       # 0 = the largest of 100M, 60M that the memory holds
BUDGETS = [float(x) for x in os.environ.get("RACE_BUDGETS", "1,4,16").split(",")]
EXTRA = float(os.environ.get("RACE_EXTRA_BUDGET", "32")) # run only if counting is ahead of the longest budget
PRICE = float(os.environ.get("RACE_PRICE", "1.38"))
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
    """Memory of one counter on n words: the word tables, the kinds' table, and the text beside them."""
    bits = max(18, math.ceil(math.log2(4.2 * n)))
    bits_k = min(bits, max(26, math.ceil(math.log2(2.6 * n))))
    return ((1 << bits) * 52 + (1 << bits_k) * 28) / 1e9 + 1.5 + n * 50 / 1e9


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
        room = 0.9 * info["ram_gb"] - 7.0                 # the transformer trains beside point B and needs about 7 GB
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


def counting(name, stream, words, info, beside_gb=0.0):
    """Three counters on `words` words of `stream`. Side by side when the memory holds three."""
    done = load("count_%s.json" % name)
    if done:
        return done
    env = {"FOLD_STREAM": stream, "MANY_WORDS": str(words), "MANY_TAG": "race" + name,
           "MANY_ORDER": ",".join(str(c) for c in KINDS), "NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    if stream == "pod":
        env["FOLD_POD_WORDS"] = str(words)
    side = 3 * need_gb(words) <= 0.9 * info["ram_gb"] - beside_gb and info["cores"] >= 4
    say("counting %s: %d words, three counters %s" % (name, words, "side by side" if side else "one after another"))
    t0 = time.time()
    oks = {}
    if side:
        def one(c):
            oks[c] = run([PY, "tests/many.py", "score", str(c)], env=env, log="count_%s_%d.txt" % (name, c))[0]
        ts = [threading.Thread(target=one, args=(c,)) for c in KINDS]
        [t.start() for t in ts]
        [t.join() for t in ts]
    else:
        for c in KINDS:
            oks[c] = run([PY, "tests/many.py", "score", str(c)], env=env, log="count_%s_%d.txt" % (name, c))[0]
    wall = time.time() - t0
    if not all(oks.values()):
        say("counting %s FAILED for %s: see runs/race/count_%s_*.txt" % (name, [c for c in KINDS if not oks[c]], name))
        return None
    ok, _ = run([PY, "tests/many.py", "summary"] + [str(c) for c in KINDS], env=env, log="count_%s.txt" % name)
    assert ok, "summing up the counters failed: see runs/race/count_%s.txt" % name
    s = json.load(open(os.path.join(HERE, "runs", "many_race%ssummary.json" % name)))
    builds = [s["alone"][str(c)]["wall_seconds"] for c in KINDS]
    out = {"name": name, "words": words, "stream": stream, "side_by_side": side, "alone": s["alone"],
           "together": s["together"], "exam": s["together"][-1]["mixture"], "product": s["together"][-1]["product"],
           "minutes_side": max(builds) / 60, "minutes_sum": sum(builds) / 60,
           "core_minutes": s["together"][-1]["cpu_seconds"] / 60, "clock_minutes_with_exam": wall / 60}
    out["minutes"] = out["minutes_side"] if side else out["minutes_sum"]       # as run on this pod
    save("count_%s.json" % name, out)
    say("counting %s: exam %.4f in %.1f minutes as run (%.1f side by side, %.1f one after another, %.1f core-minutes)"
        % (name, out["exam"], out["minutes"], out["minutes_side"], out["minutes_sum"], out["core_minutes"]))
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


def report(info, text, A, B, gpts):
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
        L.append("| %.1f | %.2f | $%.2f | %.1f |" % (g["minutes"], 100 * g["exam"], g["minutes"] / 60 * PRICE, g["passes"] or 0))
    if not gpts:
        L.append("| not run yet | | | |")
    L += ["", "| counting, three counters | words | exam | minutes as run | cost | side by side | one after another | core-minutes | transformer at the same minutes |",
          "|---|---|---|---|---|---|---|---|---|"]
    verdict = []
    for c in (A, B):
        if not c:
            continue
        t = at(curve, c["minutes"])
        late = bool(curve) and c["minutes"] > curve[-1][0]
        L.append("| point %s | %dM | %.2f | %.1f (%s) | $%.2f | %.1f | %.1f | %.1f | %s |" % (
            c["name"], round(c["words"] / 1e6), 100 * c["exam"], c["minutes"], "side by side" if c["side_by_side"] else "one after another",
            c["minutes"] / 60 * PRICE, c["minutes_side"], c["minutes_sum"], c["core_minutes"],
            "not run yet" if t is None else ("%.2f%s" % (100 * t, " (its longest run, %.1f minutes)" % curve[-1][0] if late else ""))))
        if t is not None:
            verdict.append((c["name"], c["exam"] - t))
    L.append("")
    for c in (A, B):
        if c:
            L.append("Point %s, each counter alone: %s." % (c["name"], ", ".join(
                "%s kinds %.2f in %.1f minutes" % (k, 100 * v["exam"], v["wall_seconds"] / 60) for k, v in c["alone"].items())))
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
    save("results.json", {"info": info, "text": text, "A": A, "B": B, "transformer": gpts, "price": PRICE})


def main():
    os.makedirs(RUN, exist_ok=True)
    info = load("info.json") or {"card": card(), "cores": len(os.sched_getaffinity(0)), "ram_gb": ram_gb()}
    save("info.json", info)
    say("pod: %s, %d cores, %.0f GB of memory" % (info["card"] or "NO graphics card", info["cores"], info["ram_gb"]))
    if not info["card"] and not os.environ.get("RACE_ALLOW_CPU"):
        say("STOPPED: PyTorch cannot use a graphics card here. Paste this line back to Claude.")
        return 1
    text = stage_text(info)
    res = {"A": None, "B": None, "gpt": []}
    report(info, text, None, None, [])
    # the first run of each numba function compiles it; that is not counting, so it happens before the clock
    if not os.path.exists(os.path.join(RUN, "warm.done")):
        run([PY, "tests/many.py", "score", "100"], env={"FOLD_STREAM": "big", "MANY_WORDS": "1000000", "MANY_TAG": "warm"}, log="warm.txt")
        open(os.path.join(RUN, "warm.done"), "w").write("done\n")
    res["A"] = counting("A", "big", A_WORDS, info)
    report(info, text, res["A"], None, [])
    b = text["b_words"]
    stream, words = ("pod", b) if b else ("big", None)

    def side_b():
        if b:
            res["B"] = counting("B", "pod", b, info, beside_gb=7.0)
            report(info, text, res["A"], res["B"], res["gpt"])

    tb = threading.Thread(target=side_b)
    tb.start()                                            # point B counts on the cores while the transformer trains on the card
    for m in BUDGETS:
        res["gpt"].append(transformer(m, stream, words, info))
        report(info, text, res["A"], res["B"], res["gpt"])
    tb.join()
    done = [g for g in res["gpt"] if g]
    best = max((c["exam"] for c in (res["A"], res["B"]) if c), default=0.0)
    longest = max((c["minutes"] for c in (res["A"], res["B"]) if c), default=0.0)
    if done and EXTRA > 0 and best > max(g["exam"] for g in done) and longest > max(g["minutes"] for g in done):
        say("counting is ahead of the longest transformer run and took longer than it: one more run of %g minutes" % EXTRA)
        res["gpt"].append(transformer(EXTRA, stream, words, info))
    report(info, text, res["A"], res["B"], res["gpt"])
    say("DONE. The table is in runs/race/RESULTS.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
