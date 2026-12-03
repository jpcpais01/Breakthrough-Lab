"""The registered results table, rebuilt from the saved predictions of every round.

One line per model that was scored on the test seasons, losers included: test log loss, the gap
to the closing odds with its 95% interval, and the same gap by season and on the matches whose
lineups were in the data. Writes results/table.md and results/table.json.
"""
import json
import os

import numpy as np

import data
import evaluate as ev
from blend import load_preds, market_by_source
from pipeline import DATA, OUT, Setup

ORDER = ["r1_elo", "r1_dixon_coles", "r2_gbm_pure", "r2_gbm_lineups", "r2_gbm_lineups_v2", "r3_nn_tab", "r3_nn_full",
         "blend_pure_no_lineups", "blend_gbm_nn", "blend_pure_all",
         "market_recal", "market_recal_pool", "r2_gbm_market", "r2_gbm_resid", "stack"]
LABEL = {"r1_elo": "Round 1: Elo", "r1_dixon_coles": "Round 1: Dixon-Coles", "r2_gbm_pure": "Round 2: boosting, no lineups",
         "r2_gbm_lineups": "Round 2: boosting + lineups", "r2_gbm_lineups_v2": "Round 2b: boosting + lineups + player form",
         "r3_nn_tab": "Round 3: neural net, table only", "r3_nn_full": "Round 3: neural net, team and player profiles",
         "blend_pure_no_lineups": "Blend of the models without lineups", "blend_gbm_nn": "Blend: boosting + nets",
         "blend_pure_all": "Blend of every pure model", "market_recal": "Closing odds, recalibrated (logistic)",
         "market_recal_pool": "Closing odds, recalibrated (pool)", "r2_gbm_market": "Boosting fed the odds as columns",
         "r2_gbm_resid": "Boosting that starts from the odds", "stack": "Stack: closing odds + best pure model"}
SEES_ODDS = {"market_recal", "market_recal_pool", "r2_gbm_market", "r2_gbm_resid", "stack"}


def main():
    S = Setup(verbose=False)
    y, season, scope = S.y, S.season, S.scope
    best, mk, ll = S.best_market()
    P = load_preds()
    bp = os.path.join(OUT, "preds_blend.npz")
    if os.path.exists(bp):
        z = np.load(bp)
        for k in z.files:
            if k not in ("mid", "pure", "market"):
                P[{"market_recal": "market_recal_pool"}.get(k, k)] = z[k]
    import pandas as pd
    lu = pd.read_parquet(os.path.join(DATA, "lineup_features.parquet"))
    has_lu = np.zeros(len(y), bool)
    both = (lu["lu_has_xi_h"] == 1) & (lu["lu_has_xi_a"] == 1)
    has_lu[lu.loc[both, "mid"].to_numpy()] = True
    _, src = data.market_probs(S.m, S.close_order, best)
    test = scope & np.isin(season, ev.TEST)
    rows, out = [], {"market": {"devig": best, "test_logloss_by_devig": ll, "n_test": int(test.sum()),
                                "source_share_test": {s: float((src[test] == s).mean()) for s in set(src[test])}}}
    by, _ = market_by_source(S, best)

    def gap(p, mask):
        k = mask & np.isfinite(p).all(1)
        if k.sum() < 50:
            return None
        d = ev.boot_diff(p[k], mk[k], y[k])
        return {"n": int(k.sum()), "ll": float(ev.logloss_each(p[k], y[k]).mean()), "mkt": float(ev.logloss_each(mk[k], y[k]).mean()), **d}

    masks = {"test": test, "2024/25": test & (season == 2024), "2025/26": test & (season == 2025), "2026/27": test & (season == 2026),
             "with_lineups": test & has_lu, "valid": scope & (season == ev.VALID)}
    for name in ORDER + sorted(k for k in P if k not in ORDER):
        if name not in P:
            continue
        r = {k: gap(P[name], m_) for k, m_ in masks.items()}
        r["scores"] = ev.scores(P[name][test & np.isfinite(P[name]).all(1)], y[test & np.isfinite(P[name]).all(1)])
        out[name] = r
        rows.append((name, r))
    mrow = ev.scores(mk[test], y[test])
    out["market"]["scores"] = mrow
    out["market"]["by_mask"] = {k: float(ev.logloss_each(mk[m_], y[m_]).mean()) for k, m_ in masks.items()}
    out["market"]["other_closers"] = {}
    for name in ("psc", "avgc", "bfec", "maxc", "b365c", "avg"):
        k = test & np.isfinite(by[name]).all(1)
        if k.sum() > 50:
            d = ev.boot_diff(by[name][k], mk[k], y[k])
            out["market"]["other_closers"][name] = {"n": int(k.sum()), "ll": float(ev.logloss_each(by[name][k], y[k]).mean()),
                                                    "registered_on_same": float(ev.logloss_each(mk[k], y[k]).mean()), **d}
    f = lambda g: "n/a" if g is None else "%+.4f" % g["diff"]
    lines = ["| model | sees odds | test log loss | gap to closing odds | 95% interval | Brier | RPS | accuracy | 2024/25 | 2025/26 | 2026/27 | matches with lineups | validation |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
             "| **Closing odds (the baseline)** | yes | **%.4f** | 0 | | %.4f | %.4f | %.3f | %.4f | %.4f | %.4f | %.4f | %.4f |" % (
                 mrow["logloss"], mrow["brier"], mrow["rps"], mrow["acc"], out["market"]["by_mask"]["2024/25"],
                 out["market"]["by_mask"]["2025/26"], out["market"]["by_mask"]["2026/27"], out["market"]["by_mask"]["with_lineups"],
                 out["market"]["by_mask"]["valid"])]
    for name, r in rows:
        t = r["test"]
        if t is None:
            continue
        lines.append("| %s | %s | %.4f | %+.4f | [%+.4f, %+.4f] | %.4f | %.4f | %.3f | %s | %s | %s | %s | %s |" % (
            LABEL.get(name, name), "yes" if name in SEES_ODDS else "no", t["ll"], t["diff"], t["lo"], t["hi"],
            r["scores"]["brier"], r["scores"]["rps"], r["scores"]["acc"], f(r["2024/25"]), f(r["2025/26"]), f(r["2026/27"]),
            f(r["with_lineups"]), f(r["valid"])))
    txt = "\n".join(lines)
    open(os.path.join(OUT, "table.md"), "w").write(txt + "\n")
    json.dump(out, open(os.path.join(OUT, "table.json"), "w"), indent=1)
    print(txt)
    print("\nbaseline: de-vig %s; test rows %d; source share %s" % (best, test.sum(), out["market"]["source_share_test"]))
    for name, r in out["market"]["other_closers"].items():
        print("  closer %-6s n=%5d  %.4f  (registered baseline on the same rows %.4f, diff %+.4f [%+.4f, %+.4f])" % (
            name, r["n"], r["ll"], r["registered_on_same"], r["diff"], r["lo"], r["hi"]))


if __name__ == "__main__":
    main()
