"""Summarise runs: accuracy by bin, k50, and the preregistered lines."""
import json, glob, math, sys, os
from collections import defaultdict

BINS = [1, 2, 4, 8, 16, 32, 64, 128, 320]
split = sys.argv[1] if len(sys.argv) > 1 else "test"


def k50(acc):
    prev = None
    for b in BINS:
        a = acc[b]
        if a >= 50:
            if prev is None:
                return float(b)
            pb, pa = prev
            f = (50 - pa) / (a - pa)
            return 2 ** (math.log2(pb) + f * (math.log2(b) - math.log2(pb)))
        prev = (b, a)
    return None


def low(acc):  # bins 1,2,4 pooled (equal people per bin, so mean)
    return sum(acc[b] for b in (1, 2, 4)) / 3


rows = []
for f in sorted(glob.glob("runs/*.json")):
    r = json.load(open(f))
    name = os.path.basename(f)[:-5]
    acc = {b: r["acc"].get(f"{split}|{b}", float("nan")) for b in BINS}
    rows.append((name, acc, r.get("final_loss"), r.get("seconds")))

print(f"split={split}")
print("run".ljust(24) + "".join(str(b).rjust(7) for b in BINS) + "   low    k50   loss   sec")
for name, acc, loss, sec in rows:
    k = k50(acc)
    print(name.ljust(24) + "".join(f"{acc[b]:7.1f}" for b in BINS) +
          f" {low(acc):5.1f} {('%6.1f' % k) if k else '  >320'} {loss if loss else '':>6} {sec if sec else '':>5}")


def mean_arm(prefix):
    sel = [acc for name, acc, _, _ in rows if name.startswith(prefix)]
    if not sel:
        return None
    return {b: sum(a[b] for a in sel) / len(sel) for b in BINS}, len(sel)


if len(sys.argv) > 2:  # prefixes of the chosen settings: A B C
    m = {}
    for arm, pre in zip("ABC", sys.argv[2:5]):
        m[arm] = mean_arm(pre)
        acc, n = m[arm]
        print(f"{arm} mean of {n}: " + " ".join(f"{acc[b]:.1f}" for b in BINS), "low", round(low(acc), 1), "k50", k50(acc))
    A, B, C = m["A"][0], m["B"][0], m["C"][0]
    kb, kc = k50(B), k50(C)
    ratio = (kb / kc) if (kb and kc) else (f">= {320 / kc:.1f}" if kc else "n/a")
    print("k50 ratio B/C:", ratio)
    print("C low >= 80:", low(C) >= 80, "| A low < 30:", low(A) < 30, "| B low < 30:", low(B) < 30)
    print("C vs B at 320:", round(C[320] - B[320], 1))
