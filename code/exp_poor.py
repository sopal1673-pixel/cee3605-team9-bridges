# -*- coding: utf-8 -*-
"""Extra experiment: can "entering poor condition (≥5 → ≤4)" be predicted when trained as its own label? — reuses pipeline.py functions"""
import sys, os, json, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
import pipeline as P
from sklearn.metrics import average_precision_score, roc_auc_score
yrs = sorted(int(f[:4]) for f in os.listdir(P.DATA) if f.endswith(".zip") and f[:4].isdigit())
years = {y: P.load_year(y) for y in yrs}
pairs = {y: P.make_pair(y, years) for y in yrs if (y + 1) in years}
tr = pd.concat([pairs[y] for y in (2020, 2021, 2022)], ignore_index=True)
va, te = pairs[2023], pairs[2024]
# only bridges that can enter poor condition (currently ≥5)
tr, va, te = tr[tr.low >= 5], va[va.low >= 5], te[te.low >= 5]
enc = P.Encoder().fit(tr)
out = {}
for spw in (1.0, round((tr.y_poor == 0).sum() / max(tr.y_poor.sum(), 1), 1)):
    t0 = time.time()
    m = P.fit_xgb(enc.xgb(tr), tr.y_poor.values, enc.xgb(va), va.y_poor.values,
                  dict(max_depth=8, learning_rate=0.05, min_child_weight=20, scale_pos_weight=spw))
    s = m.predict_proba(enc.xgb(te))[:, 1]
    out[f"spw={spw}"] = dict(PR_AUC=float(average_precision_score(te.y_poor, s)), ROC_AUC=float(roc_auc_score(te.y_poor, s)),
                             base=float(te.y_poor.mean()), trees=int(m.best_iteration + 1), sec=round(time.time() - t0))
    print(spw, out[f"spw={spw}"], flush=True)
imp = pd.Series(m.get_booster().get_score(importance_type="gain")).sort_values(ascending=False).head(10)
out["importance_top10"] = imp.round(2).to_dict()
json.dump(out, open(os.path.join(P.OUT, "exp_poor.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("done", out)
