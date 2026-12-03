"""Diagnostic: rare facts (1-4 sightings) answered right, by when the last sighting came (quarters of training)."""
import json, glob, sys
for f in sorted(glob.glob("runs/*.json")):
    r = json.load(open(f))
    it = r.get("items")
    if not it:
        continue
    S = r["steps"]
    out = []
    for split in ("bio", "test"):
        q = [[0, 0] for _ in range(4)]
        for s, k, a, st, c in it:
            if s != split: continue
            b = min(3, st * 4 // S)
            q[b][0] += c; q[b][1] += 1
        out.append(split + " " + " ".join(f"{100*a/max(n,1):5.1f}" for a, n in q))
    print(f.split("/")[-1][:-5].ljust(16), " | ".join(out))
