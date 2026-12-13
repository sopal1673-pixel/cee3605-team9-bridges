# -*- coding: utf-8 -*-
"""SHAP direction for the models without location (L1 · L3) — which way climate acts when the state code does not absorb regional differences (2026-12-07)
Output: results/climate/shap_direction_L1.csv · shap_direction_L3.csv · shap_importance_L1.csv · shap_importance_L3.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import pipeline as P
import xgboost as xgb
from climate_feats import N_F, P_F, E_F
from climate_exp import build, XGB_P, OUT
from climate_noloc import NUM0, VARIANTS

d = build()
tr = d[d.pair.isin([2020, 2021, 2022])].reset_index(drop=True)
va = d[d.pair == 2023].reset_index(drop=True)
te = d[d.pair == 2024].reset_index(drop=True)
samp = te.sample(50000, random_state=0)
for nm in ["L1 +평년·해안", "L3 +평년·직전·노출"]:
    extra = VARIANTS[nm]
    P.NUMF = NUM0 + extra
    enc = P.Encoder().fit(tr)
    m = P.fit_xgb(enc.xgb(tr), tr.y.values, enc.xgb(va), va.y.values, {**XGB_P, "random_state": 0})
    X = enc.xgb(samp)
    contrib = m.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
    sh = pd.DataFrame(contrib, columns=list(X.columns) + ["bias"], index=samp.index).drop(columns="bias")
    imp = sh.abs().mean().sort_values(ascending=False)
    res = []
    for c in extra + ["AGE", "CUR_LOWEST", "ADT_029"]:
        v = pd.to_numeric(X[c], errors="coerce"); ok = v.notna()
        q = pd.qcut(v[ok].rank(method="first"), 5, labels=False)
        by = sh.loc[ok, c].groupby(q.values).mean(); vq = v[ok].groupby(q.values).median()
        res.append({"변수": c, "평균|SHAP|": imp[c], "순위": int(imp.index.get_loc(c)) + 1,
                    "Spearman(값,SHAP)": float(pd.Series(v[ok].values).corr(pd.Series(sh.loc[ok, c].values), method="spearman")),
                    **{f"Q{j+1} 값": float(vq.iloc[j]) for j in range(5)},
                    **{f"Q{j+1} SHAP": float(by.iloc[j]) for j in range(5)}})
    tag = nm.split()[0]
    pd.DataFrame(res).to_csv(os.path.join(OUT, f"shap_direction_{tag}.csv"), index=False, encoding="utf-8-sig")
    imp.head(40).to_csv(os.path.join(OUT, f"shap_importance_{tag}.csv"), header=["mean_abs_shap"], encoding="utf-8-sig")
    P.log(f"{nm} 상위 12\n" + imp.head(12).round(4).to_string())
    P.log(pd.DataFrame(res)[["변수", "평균|SHAP|", "순위", "Spearman(값,SHAP)", "Q1 값", "Q5 값", "Q1 SHAP", "Q5 SHAP"]].round(3).to_string(index=False))
P.log("끝")
