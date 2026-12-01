"""Automatic textbook search on the invented world: no human and no language model in the loop.

Starts from the human textbook (sentences, half facts and half derivations) and evolves genomes of evo_lib.py.
Fitness = training tokens a fresh student needs to reach 99% on the validation exam (mean of 2 seeds; a run that
does not get there is charged the 2M cap plus a penalty for the accuracy it missed). Lower is better.
Each generation is written to runs/q/ as a job file and run by queue.sh.

    python3 evolve.py [generations]      # log: runs/evo_log.jsonl, books: books/evo/
"""
import json, os, random, sys, time
from evo_lib import WEIGHTS, HUMAN

MU, LAMBDA, CAP, SEEDS = 4, 8, 2_000_000, 2
rng = random.Random(7)


def mutate(g):
    g = dict(g)
    for _ in range(rng.choice((1, 1, 2))):
        u = rng.random()
        if u < 0.12:
            g["style"] = "stones" if g["style"] == "sent" else "sent"
        elif u < 0.24:
            g["uniform"] = not g["uniform"]
        else:
            k = rng.choice(WEIGHTS)
            g[k] = 0.1 if g[k] == 0 else round(g[k] * rng.choice((0, 0.5, 2)), 4)
    if not any(g[k] > 0 for k in WEIGHTS):
        g["derive"] = 0.5
    return g


def cross(a, b):
    return {k: rng.choice((a[k], b[k])) for k in a}


def write_book(name, g):
    path = f"books/evo/{name}.py"
    with open(path, "w") as f:
        f.write(f'"""Written by evolve.py. See evo_lib.py for what the lesson types mean."""\nfrom evo_lib import make\n\n'
                f'DECODE = {{"marker": ":"}}\nGENOME = {g!r}\nlesson = make(GENOME)\n')
    return path


def cost(r):
    return r["tokens"] if r["reached"] else CAP * (1 + 3 * (1 - r["best_acc"]))


def evaluate(gen, genomes, cap):
    jobs = []
    for i, g in enumerate(genomes):
        path = write_book(f"g{gen:02d}_{i}", g)
        jobs += [dict(tag=f"evo{gen:02d}", task="world", book=path, seed=1000 + gen * 10 + s, cap=cap, lr="ema",
                      eval_every=50_000) for s in range(SEEDS)]
    name = f"q50_evo_g{gen:02d}"
    json.dump(jobs, open(f"runs/q/{name}.json", "w"))
    while not (os.path.exists(f"runs/{name}.log") and "BATCH DONE" in open(f"runs/{name}.log").read()):
        time.sleep(3)
    res = [json.loads(l) for l in open(f"runs/{name}.jsonl")]
    out = []
    for i, g in enumerate(genomes):
        rs = [r for r in res if r["book"].endswith(f"g{gen:02d}_{i}.py")]
        fit = sum(cost(r) for r in rs) / max(len(rs), 1) if len(rs) == SEEDS else float("inf")
        out.append(dict(gen=gen, i=i, fit=fit, reached=sum(r["reached"] for r in rs), best=[r["best_acc"] for r in rs],
                        tokens=[r["tokens"] for r in rs], genome=g))
    return out


if __name__ == "__main__":
    gens = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    log = open("runs/evo_log.jsonl", "a")
    pop = evaluate(0, [HUMAN], CAP)
    runs = SEEDS
    for gen in range(1, gens + 1):
        best = min(p["fit"] for p in pop)
        cap = int(max(600_000, min(CAP, 4 * best)))
        kids = []
        while len(kids) < LAMBDA:
            ranked = sorted(pop, key=lambda p: p["fit"])
            a = ranked[min(int(rng.expovariate(1.0)), len(ranked) - 1)]["genome"]
            g = mutate(cross(a, rng.choice(ranked)["genome"]) if len(ranked) > 1 and rng.random() < 0.25 else a)
            if g not in kids and all(g != p["genome"] for p in pop):
                kids.append(g)
        scored = evaluate(gen, kids, cap)
        runs += len(kids) * SEEDS
        pop = sorted(pop + scored, key=lambda p: p["fit"])[:MU]
        for s in scored:
            log.write(json.dumps(s) + "\n")
        log.write(json.dumps(dict(gen=gen, runs=runs, cap=cap, survivors=pop)) + "\n")
        log.flush()
        print(f"gen {gen} runs {runs} cap {cap/1e6:.2f}M best {pop[0]['fit']/1e6:.3f}M {pop[0]['genome']}", flush=True)
    for f in sorted(os.listdir("runs/hold")):  # release the jobs that were waiting behind the search
        os.rename(f"runs/hold/{f}", f"runs/q/{f}")
    print("EVOLUTION DONE", flush=True)
