# -*- coding: utf-8 -*-
"""
Minimal climate experiment — XGBoost with vs without climate inputs + SHAP direction (2026-12-07)
  Same setup: training pairs 2020·2021·2022 (window W=3) · validation 2023→2024 (early stopping) · test 2024→2025
  XGB settings fixed from the pipeline.py run of 2026-12-04 (depth 8 · mcw 20 · lr 0.05 · spw 1) — only the number of trees is set by early stopping
  Variants: M0 original inputs · M1 + climate normals and distance to coast · M2 + previous 12 months · M3 + exposure between inspections (for causal interpretation)
        · M4 normals + anomalies from normal (previous 12 months, between inspections) — isolates the year-to-year part
  Average of 3 seeds · test differences by bridge-level bootstrap, 200 resamples
Output: results/climate/
"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import pipeline as P
from climate_feats import Climate, N_F, P_F, E_F
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = os.path.join(P.RESULTS, "climate")
os.makedirs(OUT, exist_ok=True)
BASE_NUMF = list(P.NUMF)
VARIANTS = {"M0 baseline": [], "M1 +normals·coast": N_F, "M2 +prev12months": N_F + P_F,
            "M3 +between-inspection exposure": N_F + P_F + E_F + ["E_MONTHS"],
            "M4 normals+anomalies": N_F + [f"PA_{v}" for v in ["FT", "FRZ", "SNOW", "PRCP", "HEAVY", "HOT"]]
                            + [f"EA_{v}" for v in ["FT", "FRZ", "SNOW", "PRCP", "HEAVY", "HOT"]] + ["E_MONTHS"]}
XGB_P = dict(max_depth=8, learning_rate=0.05, min_child_weight=20, scale_pos_weight=1)
SEEDS = [0, 1, 2]


def build():
    cp = os.path.join(P.CACHE, "pairs_climate.pkl")
    if os.path.exists(cp):
        return pd.read_pickle(cp)
    yrs = list(range(2019, 2026))                     # the PREV of the 2020 pair needs 2019
    years = {y: P.load_year(y) for y in yrs}
    cl = Climate()
    out = []
    for y in [2020, 2021, 2022, 2023, 2024]:
        m = P.make_pair(y, years)
        cty = pd.read_pickle(os.path.join(P.CACHE, f"county_{y}.pkl")).set_index("key").fips
        m = cl.attach(m, cty.reindex(m.key.values))
        out.append(m)
        P.log(f"pair {y}: {len(m):,} · climate present {m.P_FT.notna().mean():.1%} · exposure present {m.E_FT.notna().mean():.1%}")
    d = pd.concat(out, ignore_index=True)
    d.to_pickle(cp)
    return d


def main():
    d = build()
    for v in ["FT", "FRZ", "SNOW", "PRCP", "HEAVY", "HOT"]:      # anomaly from normal (only the part that varies by year)
        d[f"PA_{v}"] = d[f"P_{v}"] - d[f"N_{v}"]
        d[f"EA_{v}"] = d[f"E_{v}"] - d[f"N_{v}"]
    tr = d[d.pair.isin([2020, 2021, 2022])].reset_index(drop=True)
    va = d[d.pair == 2023].reset_index(drop=True)
    te = d[d.pair == 2024].reset_index(drop=True)
    k_te = int((te.INSPECT_FREQ_MONTHS_091 <= 12).sum())
    P.log(f"train {len(tr):,} · val {len(va):,} · test {len(te):,} · k {k_te:,}")
    rows, scores, models = [], {}, {}
    for name, extra in VARIANTS.items():
        P.NUMF = BASE_NUMF + extra
        enc = P.Encoder().fit(tr)
        Xtr, Xva, Xte = enc.xgb(tr), enc.xgb(va), enc.xgb(te)
        ss = []
        for sd in SEEDS:
            P.SEED = sd
            t0 = time.time()
            m = P.fit_xgb(Xtr, tr.y.values, Xva, va.y.values, {**XGB_P, "random_state": sd})
            s = m.predict_proba(Xte)[:, 1]; ss.append(s)
            r = P.metrics(te.y.values, s, k_te)
            rows.append({"variant": name, "seed": sd, "trees": m.best_iteration + 1,
                         "val_PR_AUC": average_precision_score(va.y.values, m.predict_proba(Xva)[:, 1]),
                         "test_PR_AUC": r["PR_AUC"], "test_ROC_AUC": r["ROC_AUC"],
                         "test_recall@k": r["recall@k"], "sec": round(time.time() - t0)})
            P.log(f"{name} seed{sd}: test PR-AUC {r['PR_AUC']:.4f} · ROC {r['ROC_AUC']:.4f} · recall@k {r['recall@k']:.4f}")
            if sd == 0:
                models[name] = (m, enc)
        scores[name] = np.mean(ss, axis=0)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "xgb_runs.csv"), index=False, encoding="utf-8-sig")
    runs = pd.DataFrame(rows)
    summ = runs.groupby("variant", sort=False)[["val_PR_AUC", "test_PR_AUC", "test_ROC_AUC", "test_recall@k"]] \
        .agg(["mean", "std"]).round(4)
    summ.to_csv(os.path.join(OUT, "xgb_summary.csv"), encoding="utf-8-sig")
    P.log("\n" + summ.to_string())

    # bridge-level bootstrap: difference from M0 using seed-averaged scores
    y = te.y.values; rng = np.random.default_rng(0); n = len(te)
    names = list(VARIANTS)
    boot = {nm: [] for nm in names[1:]}
    for _ in range(200):
        i = rng.integers(0, n, n)
        b0 = average_precision_score(y[i], scores[names[0]][i])
        for nm in names[1:]:
            boot[nm].append(average_precision_score(y[i], scores[nm][i]) - b0)
    bt = pd.DataFrame([{"vs M0": nm,
                        "PR_AUC diff(point estimate)": average_precision_score(y, scores[nm]) - average_precision_score(y, scores[names[0]]),
                        "2.5%": np.percentile(v, 2.5), "97.5%": np.percentile(v, 97.5),
                        "diff>0 share": float(np.mean(np.array(v) > 0))} for nm, v in boot.items()])
    bt.to_csv(os.path.join(OUT, "xgb_bootstrap_vs_M0.csv"), index=False, encoding="utf-8-sig")
    P.log("\n" + bt.round(4).to_string(index=False))

    # also on the contiguous U.S. only (bridges that have climate values)
    ok = te.P_FT.notna().values
    rows2 = [{"variant": nm, "contiguous-US test PR_AUC": average_precision_score(y[ok], scores[nm][ok]),
              "contiguous-US test ROC_AUC": roc_auc_score(y[ok], scores[nm][ok]), "n": int(ok.sum())} for nm in names]
    pd.DataFrame(rows2).to_csv(os.path.join(OUT, "xgb_conus_only.csv"), index=False, encoding="utf-8-sig")

    # SHAP (tree contributions) — M2 (predictable) and M3 (causal interpretation), 50,000 test rows each
    import xgboost as xgb
    samp = te.sample(50000, random_state=0)
    for nm in ["M2 +prev12months", "M3 +between-inspection exposure", "M4 normals+anomalies"]:
        m, enc = models[nm]
        P.NUMF = BASE_NUMF + VARIANTS[nm]
        X = enc.xgb(samp)
        contrib = m.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
        cols = list(X.columns) + ["bias"]
        sh = pd.DataFrame(contrib, columns=cols, index=samp.index)
        imp = sh.drop(columns="bias").abs().mean().sort_values(ascending=False)
        res = []
        for c in VARIANTS[nm] + ["AGE", "CUR_LOWEST", "ADT_029", "PERCENT_ADT_TRUCK_109", "INSPECT_FREQ_MONTHS_091"]:
            v = pd.to_numeric(X[c], errors="coerce"); ok2 = v.notna()
            if ok2.sum() < 1000:
                continue
            q = pd.qcut(v[ok2].rank(method="first"), 5, labels=False)
            by = sh.loc[ok2, c].groupby(q.values).mean()
            vq = v[ok2].groupby(q.values).median()
            res.append({"feature": c, "mean|SHAP|": imp[c], "rank": int(imp.index.get_loc(c)) + 1,
                        "Spearman(value,SHAP)": float(pd.Series(v[ok2].values).corr(pd.Series(sh.loc[ok2, c].values), method="spearman")),
                        **{f"Q{j+1} value": float(vq.iloc[j]) for j in range(5)},
                        **{f"Q{j+1} SHAP": float(by.iloc[j]) for j in range(5)}})
        tag = nm.split()[0]
        pd.DataFrame(res).to_csv(os.path.join(OUT, f"shap_direction_{tag}.csv"), index=False, encoding="utf-8-sig")
        imp.head(40).to_csv(os.path.join(OUT, f"shap_importance_{tag}.csv"), header=["mean_abs_shap"], encoding="utf-8-sig")
        P.log(f"SHAP {nm} top 15\n" + imp.head(15).round(4).to_string())
        P.log(pd.DataFrame(res)[["feature", "mean|SHAP|", "rank", "Spearman(value,SHAP)"]].round(4).to_string(index=False))
    json.dump({"run": time.strftime("%Y-%m-%d %H:%M:%S"), "xgb": XGB_P, "seeds": SEEDS, "k_test": k_te,
               "n": [len(tr), len(va), len(te)], "variants": {k: v for k, v in VARIANTS.items()}},
              open(os.path.join(OUT, "run_info.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    P.log("done")


if __name__ == "__main__":
    main()
