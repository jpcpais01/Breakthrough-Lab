"""Summarise real-text result files: python summ.py results.jsonl [tag]"""
import json, statistics, sys
from collections import defaultdict


def first(curve, bar):
    return next((t for t, a in curve if a >= bar), None)


def fmt(v):
    return "never" if v is None else f"{v/1e6:.2f}M"


rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
if len(sys.argv) > 2:
    rows = [r for r in rows if r.get("tag") == sys.argv[2]]
groups = defaultdict(list)
for r in rows:
    groups[(r.get("tag", ""), r["arm"], r["lr"])].append(r)
print(f"{'tag':10} {'textbook':12} {'lr':>7} {'runs':>4} {'hit99':>5} {'cost(median)':>12} {'to90':>18} {'to95':>18} {'best val':>14} {'final exam':>14} {'cap':>6}")
for (tag, arm, lr), rs in sorted(groups.items()):
    rs.sort(key=lambda r: r["seed"])
    hit = [r for r in rs if r["reached"]]
    cost = statistics.median(r["tokens"] if r["reached"] else float("inf") for r in rs)
    cost = "never" if cost == float("inf") else f"{cost/1e6:.2f}M"
    print(f"{tag:10} {arm:12} {lr:7g} {len(rs):4d} {len(hit):5d} {cost:>12} "
          f"{'/'.join(fmt(first(r['curve'], 0.90)) for r in rs):>18} {'/'.join(fmt(first(r['curve'], 0.95)) for r in rs):>18} "
          f"{'/'.join(f'{r['best_acc']:.3f}' for r in rs):>14} {'/'.join(f'{r['final_exam_acc']:.3f}' for r in rs):>14} {rs[0]['cap']/1e6:5.0f}M")
    for r in rs:
        print(f"{'':10}   seed {r['seed']}: {r['tokens']/1e6:.2f}M tokens, {r['seconds']/60:.1f} min, final exam split {r['final_breakdown']}")
