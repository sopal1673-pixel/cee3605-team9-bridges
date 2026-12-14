# -*- coding: utf-8 -*-
"""Isolating E_MONTHS (months until the next inspection = future information, not climate) (2026-12-08)
  X1: M0 + E_MONTHS only · X2: M4 without E_MONTHS (normals + anomalies) · X3: M3 without E_MONTHS · 2 seeds
Output: results/climate/xgb_emonths_runs.csv · xgb_emonths_bootstrap.csv (M0 seed-averaged scores are recomputed for comparison)
"""
import os, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import pipeline as P
from climate_feats import N_F, P_F, E_F
from climate_exp import build, XGB_P, OUT, BASE_NUMF
from sklearn.metrics import average_precision_score

AV = ["FT", "FRZ", "SNOW", "PRCP", "HEAVY", "HOT"]
VARIANTS = {"M0 baseline": [], "X1 M0+E_MONTHS": ["E_MONTHS"],
            "X2 normals+anomalies(E_MONTHS removed)": N_F + [f"PA_{v}" for v in AV] + [f"EA_{v}" for v in AV],
            "X3 M3 with E_MONTHS removed": N_F + P_F + E_F}


def main():
    d = build()
    for v in AV:
        d[f"PA_{v}"] = d[f"P_{v}"] - d[f"N_{v}"]; d[f"EA_{v}"] = d[f"E_{v}"] - d[f"N_{v}"]
    tr = d[d.pair.isin([2020, 2021, 2022])].reset_index(drop=True)
    va = d[d.pair == 2023].reset_index(drop=True)
    te = d[d.pair == 2024].reset_index(drop=True)
    k_te = int((te.INSPECT_FREQ_MONTHS_091 <= 12).sum())
    rows, scores = [], {}
    for name, extra in VARIANTS.items():
        P.NUMF = BASE_NUMF + extra
        enc = P.Encoder().fit(tr)
        Xtr, Xva, Xte = enc.xgb(tr), enc.xgb(va), enc.xgb(te)
        ss = []
        for sd in (0, 1):
            m = P.fit_xgb(Xtr, tr.y.values, Xva, va.y.values, {**XGB_P, "random_state": sd})
            s = m.predict_proba(Xte)[:, 1]; ss.append(s)
            r = P.metrics(te.y.values, s, k_te)
            rows.append({"variant": name, "seed": sd, "test_PR_AUC": r["PR_AUC"], "test_ROC_AUC": r["ROC_AUC"],
                         "test_recall@k": r["recall@k"]})
            P.log(f"{name} seed{sd}: test PR-AUC {r['PR_AUC']:.4f}")
        scores[name] = np.mean(ss, axis=0)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "xgb_emonths_runs.csv"), index=False, encoding="utf-8-sig")
    y = te.y.values; rng = np.random.default_rng(0); n = len(te); names = list(VARIANTS)
    boot = {nm: [] for nm in names[1:]}
    for _ in range(200):
        i = rng.integers(0, n, n); b0 = average_precision_score(y[i], scores[names[0]][i])
        for nm in names[1:]:
            boot[nm].append(average_precision_score(y[i], scores[nm][i]) - b0)
    bt = pd.DataFrame([{"vs M0": nm,
                        "PR_AUC diff(point estimate)": average_precision_score(y, scores[nm]) - average_precision_score(y, scores[names[0]]),
                        "2.5%": np.percentile(v, 2.5), "97.5%": np.percentile(v, 97.5)} for nm, v in boot.items()])
    bt.to_csv(os.path.join(OUT, "xgb_emonths_bootstrap.csv"), index=False, encoding="utf-8-sig")
    P.log("\n" + pd.DataFrame(rows).groupby("variant", sort=False)[["test_PR_AUC", "test_ROC_AUC"]].mean().round(4).to_string())
    P.log("\n" + bt.round(4).to_string(index=False))
    # for reference: correlations
    c = te[["COAST_KM", "N_FRZ", "N_SNOW", "N_FT", "LAT"]].corr(method="spearman").round(2)
    c.to_csv(os.path.join(OUT, "corr_coast_climate.csv"), encoding="utf-8-sig")
    P.log("\n" + c.to_string())


if __name__ == "__main__":
    main()
