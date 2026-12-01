"""Summarise result files: python summ.py runs/x.jsonl [...]"""
import json, statistics, sys, collections, os
rows = collections.defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        key = (r["task"], os.path.basename(r["book"])[:-3], r.get("lr", "const"), r.get("d", 96), r.get("tag", "").split("-")[0] + (f"@{r['base_lr']}" if "base_lr" in r else ""))
        rows[key].append(r)
out = []
for k, rs in rows.items():
    costs = sorted(r["tokens"] if r["reached"] else float("inf") for r in rs)
    med = costs[len(costs) // 2] if len(costs) % 2 else (costs[len(costs)//2 - 1] + costs[len(costs)//2]) / 2
    out.append((med, k, rs, costs))
for med, k, rs, costs in sorted(out, key=lambda t: (t[1][0], t[1][3], t[0])):
    cs = " ".join("--" if c == float("inf") else f"{c/1e6:.2f}" for c in costs)
    fin = [r["final_exam_acc"] for r in rs if "final_exam_acc" in r]
    fs = (" final " + " ".join(f"{x:.3f}" for x in fin)) if fin else ""
    ls = sorted(r["steps"] * r.get("batch", 64) for r in rs if r["reached"])
    fs += f" lessons {ls[len(ls) // 2] / 1e3:.0f}k" if ls else ""
    print(f"{k[0]:5} {k[1]:22} {k[2]:5} d{k[3]:<3} {k[4]:8} n={len(rs)} reached {sum(r['reached'] for r in rs)}/{len(rs)} "
          f"median {'--' if med == float('inf') else f'{med/1e6:.2f}M':>6}  [{cs}]  best {max(r['best_acc'] for r in rs):.3f} outlen {rs[0]['out_len']}{fs}")
