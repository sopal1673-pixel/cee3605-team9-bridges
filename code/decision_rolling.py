# -*- coding: utf-8 -*-
"""
Project extensions (2026-12-08): (1) a model dedicated to drops crossing an action threshold (2) repeated over 4 test years (3) probability calibration (isotonic regression on the validation pair)
  Targets: y (drop of 1 or more) · y_cross (drop crossing the 7/6 · 5/4 · 4/3 threshold) · y_poor (>=5 → <=4, scope low>=5)
  Test pair T = 2021..2024, training T-4..T-2, validation T-1 (same window of 3 as the original experiment)
  Compared: model · "rating-only rule" (ordered by the per-rating event rate in the validation pair) · random expectation
Output: results/decision/rolling_summary.csv · rolling_calibration.csv · cross_decision_curve_2024.csv · scores_2024.pkl
Usage: python decision_rolling.py
"""
import os, sys, json
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, BASE)
import pipeline as P
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression
OUT = os.path.join(P.RESULTS, "decision"); os.makedirs(OUT, exist_ok=True)
XGB_P = dict(max_depth=8, learning_rate=0.05, min_child_weight=20, scale_pos_weight=1, random_state=0)
TESTS = [2021, 2022, 2023, 2024]
rng = np.random.default_rng(0)

years = {}
for yv in range(2016, 2026):
    try: years[yv] = P.load_year(yv)
    except Exception as e: P.log(f"{yv} 읽기 실패: {e}")
P.log("읽은 연도", sorted(years))
pairs = {}
for yv in range(2017, 2025):
    if yv in years and yv + 1 in years:
        m = P.make_pair(yv, years)
        m["y_cross"] = (((m.low >= 7) & (m.low_n <= 6)) | ((m.low >= 5) & (m.low_n <= 4)) | ((m.low >= 4) & (m.low_n <= 3))).astype("int8")
        comp = m[["DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060", "CULVERT_COND_062"]].apply(pd.to_numeric, errors="coerce")
        m["n_at_low"] = comp.eq(m.low, axis=0).sum(axis=1).clip(lower=1)          # number of components at the lowest rating
        m["age_bin"] = (m.AGE.clip(0, 100) // 10).fillna(-1)
        pairs[yv] = m
        P.log(f"쌍 {yv}: n {len(m):,} · 하락 {m.y.mean():.4f} · 경계 {m.y_cross.mean():.4f} · 불량진입 {m.y_poor.mean():.4f}")

def cell_rule(va, te, tg, keys, min_n=200):
    """Simple rule: event rate per cell (keys) in the validation pair. A cell with fewer than min_n rows falls back to the cell defined by the leading keys only"""
    out = pd.Series(np.nan, index=te.index)
    for j in range(len(keys), 0, -1):
        g = va.groupby(keys[:j])[tg].agg(["mean", "size"]).reset_index()
        g = g[g["size"] >= (min_n if j > 1 else 1)].drop(columns="size")
        v = te[keys[:j]].merge(g, on=keys[:j], how="left")["mean"].values
        out = out.where(out.notna(), pd.Series(v, index=te.index))
    return out.fillna(0).values

def topk(s, yv, k, reps=10):
    """Ties are broken at random (average over reps repetitions)"""
    n = len(s); tied = pd.Series(s).nunique() < n / 10
    return float(np.mean([yv[np.lexsort((rng.random(n), -s))[:k]].sum() for _ in range(reps if tied else 1)]))

rows, cal = [], []
for T in TESTS:
    if not all(p in pairs for p in range(T - 4, T + 1)):
        P.log(f"시험 {T}: 쌍 부족 → 건너뜀"); continue
    tr0 = pd.concat([pairs[p] for p in (T - 4, T - 3, T - 2)], ignore_index=True); va0, te0 = pairs[T - 1], pairs[T]
    keep = te0[["key", "low", "low_n", "y", "y_cross", "y_poor", "INSPECT_FREQ_MONTHS_091"]].copy()
    for tg in ("y", "y_cross", "y_poor"):
        if tg == "y_poor": tr, va, te = tr0[tr0.low >= 5], va0[va0.low >= 5], te0[te0.low >= 5]
        else: tr, va, te = tr0, va0, te0
        tr, va, te = tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)
        enc = P.Encoder().fit(tr)
        m = P.fit_xgb(enc.xgb(tr), tr[tg].values, enc.xgb(va), va[tg].values, XGB_P)
        pv, pt = m.predict_proba(enc.xgb(va))[:, 1], m.predict_proba(enc.xgb(te))[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, va[tg].values)
        pc = iso.predict(pt); yt = te[tg].values.astype(float); n = len(te)
        rate = va.groupby("low")[tg].mean()                                  # rating-only rule: per-rating event rate in the validation pair
        rule = te.low.map(rate).fillna(0).values
        k = int((te0.INSPECT_FREQ_MONTHS_091 <= 12).sum()) if tg != "y_poor" else int(n * .05)
        r = {"시험쌍": T, "표적": tg, "n": n, "발생": int(yt.sum()), "기저율": float(yt.mean()), "나무": int(m.best_iteration + 1),
             "PR_AUC": float(average_precision_score(yt, pt)), "ROC_AUC": float(roc_auc_score(yt, pt)),
             "PR_AUC_등급규칙": float(average_precision_score(yt, rule)), "k": k, "k비율": k / n,
             "모델_잡음": topk(pt, yt, k), "등급규칙_잡음": topk(rule, yt, k), "무작위_기대": float(yt.sum() * k / n),
             "Brier_원": float(brier_score_loss(yt, pt)), "Brier_보정": float(brier_score_loss(yt, pc)),
             "Brier_기저": float(brier_score_loss(yt, np.full(n, va[tg].mean())))}
        for nm, keys in (("등급+부재수", ["low", "n_at_low"]), ("등급+부재수+연령", ["low", "n_at_low", "age_bin"])):
            sr = cell_rule(va, te, tg, keys)
            r[f"{nm}_잡음"] = topk(sr, yt, k); r[f"모델/{nm}"] = r["모델_잡음"] / r[f"{nm}_잡음"]; r[f"PR_AUC_{nm}"] = float(average_precision_score(yt, sr))
            if tg == "y_cross" and nm == "등급+부재수+연령": keep_rule = pd.DataFrame({"key": te.key.values, "rule3_y_cross": sr})
        r["모델_재현율"] = r["모델_잡음"] / yt.sum(); r["등급규칙_재현율"] = r["등급규칙_잡음"] / yt.sum()
        r["모델/등급규칙"] = r["모델_잡음"] / r["등급규칙_잡음"]
        if tg == "y_cross":                                                 # what if threshold-crossing drops are picked using the drop-model score?
            r["하락모델_잡음"] = topk(keep["p_y"].values, yt, k)
        rows.append(r); P.log(json.dumps(r, ensure_ascii=False))
        q = pd.qcut(pt, 10, labels=False, duplicates="drop")
        c = pd.DataFrame({"q": q, "p": pt, "pc": pc, "y": yt}).groupby("q").agg(n=("y", "size"), 예측=("p", "mean"), 보정예측=("pc", "mean"), 실제=("y", "mean")).reset_index()
        c.insert(0, "표적", tg); c.insert(0, "시험쌍", T); cal.append(c)
        s = pd.DataFrame({"key": te.key.values, f"p_{tg}": pt, f"pc_{tg}": pc})
        keep = keep.merge(s, on="key", how="left")
    keep = keep.merge(keep_rule, on="key", how="left")
    keep.to_pickle(os.path.join(OUT, f"scores_{T}.pkl"))
    if T == 2024:
        yv = keep.y_cross.values.astype(float); n = len(keep); dc = []
        for col, nm in (("p_y_cross", "원"), ("pc_y_cross", "보정")):
            p = keep[col].values
            for thr in [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]:
                w = thr / (1 - thr); act = p >= thr
                dc.append({"확률": nm, "임계확률": thr, "비용비": (1 - thr) / thr, "조치_교량수": int(act.sum()), "잡은_경계하락": int(yv[act].sum()),
                           "정밀도": float(yv[act].mean()) if act.any() else np.nan,
                           "순편익_모델": (yv[act].sum() - w * (1 - yv[act]).sum()) / n, "순편익_전부": (yv.sum() - w * (n - yv.sum())) / n,
                           "순편익_단순규칙(등급+부재수+연령)": (lambda a: (yv[a].sum() - w * (1 - yv[a]).sum()) / n)(keep.rule3_y_cross.values >= thr)})
        pd.DataFrame(dc).to_csv(os.path.join(OUT, "cross_decision_curve_2024.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "rolling_summary.csv"), index=False, encoding="utf-8-sig")
    pd.concat(cal).to_csv(os.path.join(OUT, "rolling_calibration.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
R = pd.DataFrame(rows)
P.log("\n" + R[["시험쌍", "표적", "n", "기저율", "PR_AUC", "PR_AUC_등급규칙", "k", "모델_잡음", "등급규칙_잡음", "무작위_기대", "모델/등급규칙", "등급+부재수_잡음", "등급+부재수+연령_잡음", "모델/등급+부재수+연령", "하락모델_잡음", "Brier_원", "Brier_보정", "Brier_기저"]].round(4).to_string(index=False))
P.log("끝")
