# -*- coding: utf-8 -*-
"""
Compare the ordering from a model dedicated to entering poor condition (current lowest rating >=5 → <=4 next year) with conventional orderings (2026-12-08)
  - Scope: bridges in the test pair (2024→2025) whose current lowest rating is >=5
  - Orderings: entering-poor model · drop model (decision_value.py score) · lowest rating first · oldest first · largest area first · model x area · random
  - Captured: number of bridges entering poor · deck area that became poor · NHS share of that area
Output: results/decision/poor_capture_by_order.csv · poor_decision_curve.csv · poor_info.json
Usage: python decision_poor.py
"""
import os, sys, json
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import pipeline as P
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = os.path.join(P.RESULTS, "decision"); os.makedirs(OUT, exist_ok=True)
XGB_P = dict(max_depth=8, learning_rate=0.05, min_child_weight=20, scale_pos_weight=1)
SEEDS = [0, 1, 2]

years = {y: P.load_year(y) for y in range(2019, 2026)}
d = pd.concat([P.make_pair(y, years) for y in [2020, 2021, 2022, 2023, 2024]], ignore_index=True)
d = d[d.low >= 5]
tr = d[d.pair.isin([2020, 2021, 2022])].reset_index(drop=True)
va = d[d.pair == 2023].reset_index(drop=True)
te = d[d.pair == 2024].reset_index(drop=True)
enc = P.Encoder().fit(tr)
Xtr, Xva, Xte = enc.xgb(tr), enc.xgb(va), enc.xgb(te)
ss, trees = [], []
for sd in SEEDS:
    m = P.fit_xgb(Xtr, tr.y_poor.values, Xva, va.y_poor.values, {**XGB_P, "random_state": sd})
    ss.append(m.predict_proba(Xte)[:, 1]); trees.append(int(m.best_iteration + 1))
    P.log(f"seed{sd}: 나무 {trees[-1]} · PR-AUC {average_precision_score(te.y_poor, ss[-1]):.4f}")
te["p_poor"] = np.mean(ss, axis=0)

sc = pd.read_pickle(os.path.join(OUT, "test_scored.pkl"))[["key", "score", "DECK_AREA", "HIGHWAY_SYSTEM_104"]]
t = te.merge(sc, on="key", how="left").reset_index(drop=True)
n = len(t); y = t.y_poor.values.astype(float)
area = t.DECK_AREA.fillna(0).clip(lower=0).values
nhs = (t.HIGHWAY_SYSTEM_104 == "1").values.astype(float)
p = t.p_poor.values
rng = np.random.default_rng(0)
info = {"n": n, "poor": int(y.sum()), "base_rate": float(y.mean()), "trees": trees,
        "PR_AUC": float(average_precision_score(y, p)), "ROC_AUC": float(roc_auc_score(y, p)),
        "PR_AUC_하락모델점수": float(average_precision_score(y, t.score.fillna(0))),
        "n_low5": int((t.low == 5).sum()), "poor_from_low5": int(y[t.low.values == 5].sum()),
        "poor_area_total": float((y * area).sum()), "poor_area_nhs": float((y * area * nhs).sum()),
        "score_missing": float(t.score.isna().mean())}

orders = {
    "불량 진입 모델": p,
    "하락 모델": t.score.fillna(0).values,
    "등급 낮은 순": -t.low.values,
    "오래된 순": t.AGE.fillna(-1).values,
    "바닥판 면적 큰 순": area,
    "불량 진입 모델 x 면적": p * area,
}
ks = {"1%": int(n * .01), "2%": int(n * .02), "5%": int(n * .05), "10%": int(n * .10), "등급5 전체": int((t.low == 5).sum())}
tot = {"poor": y.sum(), "area": (y * area).sum(), "nhs_area": (y * area * nhs).sum()}
rows, cum_model = [], None
for name, s in list(orders.items()) + [("무작위", None)]:
    reps = 20 if (s is None or pd.Series(s).nunique() < n / 10) else 1
    acc = {kn: {m: [] for m in tot} for kn in ks}; need = {kn: [] for kn in ks}
    for _ in range(reps):
        o = rng.permutation(n) if s is None else np.lexsort((rng.random(n), -s))
        cy = np.cumsum(y[o])
        if name == "불량 진입 모델":
            cum_model = cy
        for kn, k in ks.items():
            top = o[:k]
            acc[kn]["poor"].append(y[top].sum()); acc[kn]["area"].append((y * area)[top].sum())
            acc[kn]["nhs_area"].append((y * area * nhs)[top].sum())
            j = np.searchsorted(cy, cum_model[k - 1]); need[kn].append(j + 1 if j < n else np.nan)
    for kn, k in ks.items():
        r = {"순서": name, "예산": kn, "k": k}
        for m in tot:
            v = float(np.mean(acc[kn][m])); r[f"{m}_잡음"] = v; r[f"{m}_비율"] = v / float(tot[m])
        r["정밀도"] = r["poor_잡음"] / k
        r["같은_건수에_필요한_점검수"] = float(np.nanmean(need[kn]))
        rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "poor_capture_by_order.csv"), index=False, encoding="utf-8-sig")

# Within rating 5 only? (conventional practice inspects all rating-5 bridges → can the model order them within that group?)
m5 = t.low.values == 5
info["등급5_안_PR_AUC"] = float(average_precision_score(y[m5], p[m5])); info["등급5_안_기저율"] = float(y[m5].mean())
o5 = np.argsort(-p[m5]); c5 = np.cumsum(y[m5][o5]) / y[m5].sum()
info["등급5_안_상위비율별_재현율"] = {f"{int(q*100)}%": float(c5[int(m5.sum() * q) - 1]) for q in (.05, .10, .20, .30, .50)}

dc = []
for thr in [0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20]:
    w = thr / (1 - thr); act = p >= thr
    nb_m = (y[act].sum() - w * (1 - y[act]).sum()) / n
    nb_all = (y.sum() - w * (n - y.sum())) / n
    a5 = m5; nb_5 = (y[a5].sum() - w * (1 - y[a5]).sum()) / n
    dc.append({"임계확률": thr, "비용비(놓침/헛조치)": (1 - thr) / thr, "조치_교량수": int(act.sum()), "잡은_불량진입": int(y[act].sum()),
               "정밀도": float(y[act].mean()) if act.any() else np.nan, "순편익_모델": nb_m, "순편익_전부": nb_all, "순편익_등급5전부": nb_5})
pd.DataFrame(dc).to_csv(os.path.join(OUT, "poor_decision_curve.csv"), index=False, encoding="utf-8-sig")
json.dump(info, open(os.path.join(OUT, "poor_info.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
P.log(json.dumps(info, ensure_ascii=False, indent=1))
P.log("\n" + res.round(4).to_string(index=False))
P.log("\n" + pd.DataFrame(dc).round(5).to_string(index=False))
