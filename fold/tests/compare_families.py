"""Where the transformer leads and trails the kinds-only model, family by family.

    python tests/compare_families.py dev|test
"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
half = sys.argv[1] if len(sys.argv) > 1 else "dev"
k = json.load(open(os.path.join(HERE, "runs", "fold_final_off_9800k.json")))["blimp_" + half]
f = json.load(open(os.path.join(HERE, "runs", "fold_final_9800k.json")))["blimp_" + half]
if half == "dev":
    g = json.load(open(os.path.join(HERE, "runs", "gpt_main.json")))["blimp_dev"]
else:
    g = json.load(open(os.path.join(HERE, "runs", "gpt_main_blimp_test.json")))
names = [n for n in k if n != "MEAN"]
d = sorted(((g[n] - k[n], n) for n in names))
print("BLiMP %s: transformer %.2f, kinds only %.2f, Fold %.2f" % (half, 100 * g["MEAN"], 100 * k["MEAN"], 100 * f["MEAN"]))
lead = [x for x in d if x[0] > 0.05]
trail = [x for x in d if x[0] < -0.05]
print("transformer ahead by more than 5 points in %d families (sum %+.1f points of the mean), behind in %d (sum %+.1f), within 5 in %d" % (
    len(lead), 100 * sum(x[0] for x in lead) / len(names), len(trail), 100 * sum(x[0] for x in trail) / len(names), len(names) - len(lead) - len(trail)))
print("below 45%%: transformer %d families, kinds only %d; below 30%%: %d and %d" % (
    sum(g[n] < 0.45 for n in names), sum(k[n] < 0.45 for n in names), sum(g[n] < 0.30 for n in names), sum(k[n] < 0.30 for n in names)))
for dl, n in d[:12]:
    print("  %+.2f  transformer %.2f  kinds %.2f  %s" % (dl, g[n], k[n], n))
print("  ...")
for dl, n in d[-22:]:
    print("  %+.2f  transformer %.2f  kinds %.2f  %s" % (dl, g[n], k[n], n))
