# -*- coding: utf-8 -*-
"""Follow-up experiments checking points raised in an independent review — output: results/main/exp_checks.json
 A. Random split: record-level vs bridge-level (zero overlap) — same XGB settings
 B. Train on the 2021–2023 pairs (validation pair included) → test 2024 (effect of the 2-year gap)
 C. recall@k by inspection-interval stratum (k per stratum = that stratum's share) · interval mix of the top k
 D. Corrected reversal check: only drops that were re-inspected in 2025
"""
import sys, os, json, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
import pipeline as P
from sklearn.metrics import average_precision_score
yrs = sorted(int(f[:4]) for f in os.listdir(P.DATA) if f.endswith(".zip") and f[:4].isdigit())
years = {y: P.load_year(y) for y in yrs}
pairs = {y: P.make_pair(y, years) for y in yrs if (y + 1) in years}
best = dict(max_depth=8, learning_rate=0.05, min_child_weight=20, scale_pos_weight=1)
tr = pd.concat([pairs[y] for y in (2020, 2021, 2022)], ignore_index=True)
va, te = pairs[2023], pairs[2024]
k_te = int((te.INSPECT_FREQ_MONTHS_091 <= 12).sum())
out = {}
def run(trd, esd, ted, k):
    enc = P.Encoder().fit(trd)
    m = P.fit_xgb(enc.xgb(trd), trd.y.values, enc.xgb(esd), esd.y.values, best)
    s = m.predict_proba(enc.xgb(ted))[:, 1]
    r = P.metrics(ted.y.values, s, k); r["trees"] = int(m.best_iteration + 1); return r, s
# baseline (time split) — re-run to get the scores
t0 = time.time(); r0, s0 = run(tr, va, te, k_te); out["time_split"] = r0; print("time", r0, round(time.time()-t0), flush=True)
# A
pool = pd.concat([tr, va, te], ignore_index=True)
rng = np.random.default_rng(0)
u = rng.random(len(pool))
k_scale = k_te / len(te)
ra, _ = run(pool[u < .72], pool[(u >= .72) & (u < .8)], pool[u >= .8], int(round((u >= .8).sum() * k_scale)))
out["random_record"] = ra; print("rec", ra, flush=True)
keys = pool.key.unique(); g = pd.Series(rng.random(len(keys)), index=keys); ub = pool.key.map(g).values
rb, _ = run(pool[ub < .72], pool[(ub >= .72) & (ub < .8)], pool[ub >= .8], int(round((ub >= .8).sum() * k_scale)))
out["random_bridge"] = rb; print("bridge", rb, flush=True)
# B: train on 2021–2023; early stopping on a random 10% of the training set
trB = pd.concat([pairs[y] for y in (2021, 2022, 2023)], ignore_index=True)
uB = np.random.default_rng(1).random(len(trB))
rB, _ = run(trB[uB >= .1], trB[uB < .1], te, k_te); out["train_2021_2023"] = rB; print("B", rB, flush=True)
# C: interval mix of the top k + recall@k by stratum
te2 = te.assign(score=s0); te2["top"] = te2.score.rank(ascending=False, method="first") <= k_te
cyc = te2.INSPECT_FREQ_MONTHS_091.clip(upper=48).fillna(-1)
comp = {}
for c in (12, 24, 48):
    mask = (cyc <= 12) if c == 12 else ((cyc > 12) & (cyc <= 24) if c == 24 else (cyc > 24))
    sub = te2[mask]
    kk = int(round(len(sub) * k_scale))
    comp[f"<= {c}" if c == 12 else (f"13–24" if c == 24 else ">24")] = dict(
        pool_share=float(mask.mean()), topk_share=float(te2[mask].top.sum() / k_te), drop_rate=float(sub.y.mean()),
        recall_at_own_k=P.recall_at_k(sub.y.values, sub.score.values, kk), PR_AUC=float(average_precision_score(sub.y, sub.score)))
out["by_cycle"] = comp; print("C", comp, flush=True)
# D: reversal (only 2023→24 drops re-inspected in 2025)
encv = P.Encoder().fit(tr)
import xgboost
mv = P.fit_xgb(encv.xgb(tr), tr.y.values, encv.xgb(va), va.y.values, best)
sv = mv.predict_proba(encv.xgb(va))[:, 1]
k_va = int((va.INSPECT_FREQ_MONTHS_091 <= 12).sum())
v2 = va[["key", "low", "low_n", "y", "DATE_OF_INSPECT_090_n"]].copy(); v2["score"] = sv
v2["top"] = v2.score.rank(ascending=False, method="first") <= k_va
nx = years[2025][["key", "low", "DATE_OF_INSPECT_090"]].rename(columns={"low": "low_nn", "DATE_OF_INSPECT_090": "d25"})
v2 = v2.merge(nx, on="key", how="left")
dr = v2[(v2.y == 1) & v2.d25.notna() & (v2.d25 != v2.DATE_OF_INSPECT_090_n)]
rev = dr.low_nn > dr.low_n
out["reversal_fixed"] = dict(drops_reinspected=int(len(dr)), reversed=int(rev.sum()), reversal_rate=float(rev.mean()),
                             topk_reversed=float(dr[rev].top.mean()), topk_kept=float(dr[~rev].top.mean()))
print("D", out["reversal_fixed"], flush=True)
json.dump(out, open(os.path.join(P.OUT, "exp_checks.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("done")
