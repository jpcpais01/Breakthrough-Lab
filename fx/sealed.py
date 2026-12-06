"""Final scoring of the chosen models against the preregistered lines. Writes fx/results/table.md and sealed.json.

Reads saved forecasts (/data/preds_*). k per model and horizon is picked on validation (best C1 mean), then used once on test.
"""
import os, json
import numpy as np
from common import load, skill, trade, trade_summary, price_level, HORIZONS

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
KS = [1, 1.5, 2, 3]


def P(name):
    return np.load(f"/data/preds_{name}.npz")


def models(split):
    b, n = P(f"baselines_{split}"), P(f"nn_mlp_es_{split}")
    c, x = P(f"cross_{split}"), P(f"nn_xmlp_{split}")
    main = {}
    for h in HORIZONS:
        main[("ridge", h)] = b[f"ridge{h}"]
        main[("lgb", h)] = b[f"lgb{h}"]
        main[("nn", h)] = n[f"nn{h}"]
        main[("blend", h)] = (b[f"lgb{h}"] + n[f"nn{h}"]) / 2
    cross = {}
    for h in HORIZONS:
        cross[("eur_only", h)] = c[f"eur_only{h}"]
        cross[("cross", h)] = c[f"cross{h}"]
        cross[("cross_nn", h)] = x[f"nn{h}"]
        cross[("cross_blend", h)] = (c[f"cross{h}"] + x[f"nn{h}"]) / 2
    return main, cross


def pick_k(d, f, h, price):
    best = max(KS, key=lambda k: (lambda p: p[0].mean() if len(p[0]) >= 20 else -9)(trade(d, f, h, k, "C1", price)))
    return best


def fmt_ci(ci):
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


rows, out = [], {}
for track, (vpart, tpart, cross) in {"main (test 2022 H1)": ("val", "test", False),
                                     "A: other pairs (test 2018 H1)": ("xval", "xtest", True)}.items():
    dv, dt = load(vpart, cross=cross), load(tpart, cross=cross)
    pv, pt = price_level(dv), price_level(dt)
    mv, mt = models("val")[int(cross)], models("test")[int(cross)]
    base_name = "ridge" if not cross else "eur_only"
    for (name, h), ft in mt.items():
        fv = mv[(name, h)]
        assert len(ft) == len(dt["t"]) and len(fv) == len(dv["t"])
        sk_v = skill(dv, fv, h, boot=False)
        sk = skill(dt, ft, h, base=mt[(base_name, h)] if name != base_name else None)
        k = pick_k(dv, fv, h, pv)
        r = {"val_r2": sk_v["r2"], "test_r2": sk["r2"], "test_r2_ci": list(sk["r2_ci"]), "corr": sk["corr"], "k": k}
        if "dr2_vs_base" in sk:
            r["gain_vs_" + base_name] = sk["dr2_vs_base"]; r["gain_ci"] = list(sk["dr2_ci"])
        for cost in ["C0", "C1", "C2"]:
            pnl, tt = trade(dt, ft, h, k, cost, pt)
            s = trade_summary(pnl, tt, boot=True)
            r[cost] = {"n": s["n"], "mean": s["mean"], "ci": list(s.get("ci", [np.nan, np.nan]))}
        r["W2"] = bool(r["C1"]["n"] >= 500 and r["C1"]["ci"][0] > 0)
        r["W3"] = bool(r["C2"]["n"] >= 500 and r["C2"]["ci"][0] > 0)
        out[f"{track}|{name}|{h}"] = r
        rows.append((track, name, h, r))
        print(track, name, h, f"R2 test {sk['r2']*100:+.3f}% {fmt_ci(np.array(sk['r2_ci'])*100)}  k={k}  "
              f"C1 n={r['C1']['n']} {r['C1']['mean']:+.3f} {fmt_ci(r['C1']['ci'])}  W2={r['W2']}", flush=True)

json.dump(out, open(f"{RES}/sealed.json", "w"), indent=1, default=float)
with open(f"{RES}/table.md", "w") as f:
    f.write("| track | model | h (s) | R² val % | R² test % [95%] | gain vs baseline % [95%] | k | C0 pips/trade | C1 trades | C1 pips/trade [95%] | C2 pips/trade |\n")
    f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
    for track, name, h, r in rows:
        g = next((v for kk, v in r.items() if kk.startswith("gain_vs")), None)
        gs = f"{g*100:+.3f} [{r['gain_ci'][0]*100:+.3f}, {r['gain_ci'][1]*100:+.3f}]" if g is not None else "baseline"
        f.write(f"| {track} | {name} | {h} | {r['val_r2']*100:+.3f} | {r['test_r2']*100:+.3f} [{r['test_r2_ci'][0]*100:+.3f}, {r['test_r2_ci'][1]*100:+.3f}] | "
                f"{gs} | {r['k']} | {r['C0']['mean']:+.3f} | {r['C1']['n']} | {r['C1']['mean']:+.3f} [{r['C1']['ci'][0]:+.3f}, {r['C1']['ci'][1]:+.3f}] | {r['C2']['mean']:+.3f} (n={r['C2']['n']}) |\n")
print("written", f"{RES}/table.md")
