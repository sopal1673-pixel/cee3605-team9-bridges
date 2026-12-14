# -*- coding: utf-8 -*-
"""
Does climate fill the gap when location variables (state code, latitude, longitude) are removed? — XGB (2026-12-07)
  U.S. state codes and coordinates mean nothing when transferred to Korea → "no location + climate" is the form of a model that could transfer
  L0 no location · L1 L0 + normals and distance to coast · L3 L0 + normals, previous 12 months, exposure between inspections · 2 seeds
Output: results/climate/xgb_noloc_*.csv
"""
import os, sys, time
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import pipeline as P
from climate_feats import N_F, P_F, E_F
from climate_exp import build, XGB_P, OUT
from sklearn.metrics import average_precision_score

NUM0 = [c for c in P.NUMF if c not in ("LAT", "LON")]
P.CAT = [c for c in P.CAT if c != "STATE_CODE_001"]
VARIANTS = {"L0 no location": [], "L1 +normals·coast": N_F, "L3 +normals·prev·exposure": N_F + P_F + E_F + ["E_MONTHS"]}


def main():
    d = build()
    tr = d[d.pair.isin([2020, 2021, 2022])].reset_index(drop=True)
    va = d[d.pair == 2023].reset_index(drop=True)
    te = d[d.pair == 2024].reset_index(drop=True)
    k_te = int((te.INSPECT_FREQ_MONTHS_091 <= 12).sum())
    rows, scores = [], {}
    for name, extra in VARIANTS.items():
        P.NUMF = NUM0 + extra
        enc = P.Encoder().fit(tr)
        Xtr, Xva, Xte = enc.xgb(tr), enc.xgb(va), enc.xgb(te)
        ss = []
        for sd in (0, 1):
            m = P.fit_xgb(Xtr, tr.y.values, Xva, va.y.values, {**XGB_P, "random_state": sd})
            s = m.predict_proba(Xte)[:, 1]; ss.append(s)
            r = P.metrics(te.y.values, s, k_te)
            rows.append({"variant": name, "seed": sd, "trees": m.best_iteration + 1,
                         "test_PR_AUC": r["PR_AUC"], "test_ROC_AUC": r["ROC_AUC"], "test_recall@k": r["recall@k"]})
            P.log(f"{name} seed{sd}: test PR-AUC {r['PR_AUC']:.4f} · ROC {r['ROC_AUC']:.4f}")
        scores[name] = np.mean(ss, axis=0)
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT, "xgb_noloc_runs.csv"), index=False, encoding="utf-8-sig")
    y = te.y.values; rng = np.random.default_rng(0); n = len(te); names = list(VARIANTS)
    boot = {nm: [] for nm in names[1:]}
    for _ in range(200):
        i = rng.integers(0, n, n); b0 = average_precision_score(y[i], scores[names[0]][i])
        for nm in names[1:]:
            boot[nm].append(average_precision_score(y[i], scores[nm][i]) - b0)
    bt = pd.DataFrame([{"vs L0": nm,
                        "PR_AUC diff(point estimate)": average_precision_score(y, scores[nm]) - average_precision_score(y, scores[names[0]]),
                        "2.5%": np.percentile(v, 2.5), "97.5%": np.percentile(v, 97.5)} for nm, v in boot.items()])
    bt.to_csv(os.path.join(OUT, "xgb_noloc_bootstrap.csv"), index=False, encoding="utf-8-sig")
    P.log("\n" + runs.groupby("variant", sort=False)[["test_PR_AUC", "test_ROC_AUC", "test_recall@k"]].mean().round(4).to_string())
    P.log("\n" + bt.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
