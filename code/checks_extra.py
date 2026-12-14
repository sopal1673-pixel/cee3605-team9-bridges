"""Extra checks added after review (2026-12-12) -> results/checks/
   python checks_extra.py   (about 15 min; needs the NBI files)
1) 95% intervals for the test metrics: state-level cluster bootstrap; model differences are paired on the same resamples
2) Grid edge extension: depth 10 · min_child_weight 50 (validation pair only)
3) Drop rate by rating (all year pairs), for the data figure
4) Subgroup residuals (observed drop rate − mean predicted probability): age band · material · owner · traffic · state
5) Demo table: top and bottom bridges of one state
Uses the functions and settings of pipeline.py unchanged; the training window and hyperparameters are fixed to the values in run_info.json.
"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P

OUT = os.path.join(P.RESULTS, "checks")
os.makedirs(OUT, exist_ok=True)
B = 1000
log = P.log


def ap_weighted(y, s_order_desc, s_sorted, w):
    """Same definition as sklearn average_precision_score (ties grouped at one threshold), with sample weights w."""
    yw = (y * w)[s_order_desc]; nw = ((1 - y) * w)[s_order_desc]
    tp = np.cumsum(yw); fp = np.cumsum(nw)
    last = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]   # end of a block of tied scores
    tp, fp = tp[last], fp[last]
    P_ = tp / np.maximum(tp + fp, 1e-12); R = tp / max(tp[-1], 1e-12)
    return float(np.sum(np.diff(np.r_[0, R]) * P_))


def recall_k_weighted(y, order, w, frac):
    yw = (y * w)[order]; ww = w[order]
    cw = np.cumsum(ww); k = frac * cw[-1]
    return float(yw[cw <= k].sum() / max(yw.sum(), 1e-12))


def main():
    info = json.load(open(os.path.join(P.RESULTS, "main", "run_info.json"), encoding="utf-8"))   # settings chosen by pipeline.py
    yrs = sorted(int(f[:4]) for f in os.listdir(P.DATA) if f.endswith(".zip") and f[:4].isdigit())
    years = {y: P.load_year(y) for y in yrs}
    pairs = {y: P.make_pair(y, years) for y in yrs if (y + 1) in years}

    # 3) drop rate by rating
    rows = []
    for y, p in pairs.items():
        g = p.groupby("low").y.agg(["size", "mean"])
        for r, v in g.iterrows():
            rows.append({"pair": y, "rating": int(r), "n": int(v["size"]), "drop_rate": float(v["mean"])})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "drop_rate_by_rating.csv"), index=False, encoding="utf-8-sig")
    log("saved drop rate by rating")

    va, te = pairs[P.VAL_PAIR], pairs[P.TEST_PAIR]
    k_va = int((va.INSPECT_FREQ_MONTHS_091 <= 12).sum()); k_te = int((te.INSPECT_FREQ_MONTHS_091 <= 12).sum())
    train_pairs = sorted(y for y in pairs if y < P.VAL_PAIR)[-info["window"]:]
    tr = pd.concat([pairs[y] for y in train_pairs], ignore_index=True)
    enc = P.Encoder().fit(tr)
    Xtr, Xva, Xte = enc.xgb(tr), enc.xgb(va), enc.xgb(te)
    ytr, yva, yte = tr.y.values, va.y.values, te.y.values

    # 2) extend the grid edge (learning rate 0.1, validation only)
    grid_rows = []
    for d, c in [(8, 20), (10, 20), (8, 50), (10, 50), (12, 50)]:
        gp = dict(max_depth=d, learning_rate=0.1, min_child_weight=c, scale_pos_weight=1)
        t0 = time.time(); m = P.fit_xgb(Xtr, ytr, Xva, yva, gp)
        r = P.metrics(yva, m.predict_proba(Xva)[:, 1], k_va)
        grid_rows.append({**gp, "trees": m.best_iteration + 1, "val_PR_AUC": r["PR_AUC"],
                          "val_recall@k": r["recall@k"], "sec": round(time.time() - t0)})
        log(f"grid extension depth {d} mcw {c} → val PR-AUC {r['PR_AUC']:.4f}")
        pd.DataFrame(grid_rows).to_csv(os.path.join(OUT, "grid_edge_check.csv"), index=False, encoding="utf-8-sig")

    # retrain the final model (same settings) -> test scores
    xb = {k: v for k, v in info["xgb_best"].items() if k != "trees"}
    xgbm = P.fit_xgb(Xtr, ytr, Xva, yva, xb)
    Dtr, Dva, Dte = enc.dense(tr), enc.dense(va), enc.dense(te)
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=0.01, max_iter=300).fit(Dtr, ytr)
    mb = info["mlp_best"]
    net, _ = P.fit_mlp(Dtr, ytr, Dva, yva, mb["hidden"], mb["dropout"], mb["lr"], max_epochs=30)
    S = {"B2 current rating": te.low.values.astype(float),
         "B3 logistic": lr.predict_proba(Dte)[:, 1],
         "XGBoost": xgbm.predict_proba(Xte)[:, 1],
         "MLP": P.predict_mlp(net, Dte)}
    np.savez_compressed(os.path.join(OUT, "test_scores.npz"), key=te.key.values.astype(str), y=yte,
                        **{k.replace(" ", "_"): v for k, v in S.items()})
    from sklearn.metrics import average_precision_score
    point = {k: {"PR_AUC": float(average_precision_score(yte, v)),
                 "recall@k": P.recall_at_k(yte, v, k_te, reps=20 if k.startswith("B2") else 1)} for k, v in S.items()}
    log("retrained test scores", json.dumps(point, ensure_ascii=False))

    # 1) state-level cluster bootstrap
    st = te.STATE_CODE_001.values; ust, sidx = np.unique(st, return_inverse=True)
    rng = np.random.default_rng(0); tie = rng.random(len(yte))
    frac = k_te / len(yte)
    prep = {}
    for k, v in S.items():
        o = np.lexsort((tie, -v)); prep[k] = (o, v[o])
    boot = []
    for b in range(B):
        mult = np.bincount(rng.integers(0, len(ust), len(ust)), minlength=len(ust)).astype(float)
        w = mult[sidx]
        row = {}
        for k, (o, ss) in prep.items():
            row[k + "|PR_AUC"] = ap_weighted(yte, o, ss, w)
            row[k + "|recall@k"] = recall_k_weighted(yte, o, w, frac)
        boot.append(row)
        if (b + 1) % 200 == 0:
            log(f"bootstrap {b + 1}/{B}")
    bt = pd.DataFrame(boot); bt.to_csv(os.path.join(OUT, "test_bootstrap_draws.csv"), index=False)
    out = []
    for k in S:
        for m in ("PR_AUC", "recall@k"):
            x = bt[f"{k}|{m}"]
            out.append({"model": k, "metric": m, "point": point[k][m],
                        "lo": float(x.quantile(.025)), "hi": float(x.quantile(.975))})
    for a, c in [("XGBoost", "MLP"), ("XGBoost", "B3 logistic"), ("XGBoost", "B2 current rating"), ("MLP", "B3 logistic")]:
        for m in ("PR_AUC", "recall@k"):
            dlt = bt[f"{a}|{m}"] - bt[f"{c}|{m}"]
            out.append({"model": f"{a} − {c}", "metric": m, "point": point[a][m] - point[c][m],
                        "lo": float(dlt.quantile(.025)), "hi": float(dlt.quantile(.975)),
                        "share_le_0": float((dlt <= 0).mean())})
    pd.DataFrame(out).to_csv(os.path.join(OUT, "test_metrics_ci.csv"), index=False, encoding="utf-8-sig")
    log("\n" + pd.DataFrame(out).round(4).to_string(index=False))

    # 4) subgroup residuals (XGBoost)
    p = S["XGBoost"]
    d = te.assign(p=p, top=pd.Series(p).rank(ascending=False, method="first").values <= k_te)
    age = pd.cut(d.AGE, [-1, 10, 25, 50, 75, 300], labels=["0-10", "11-25", "26-50", "51-75", "76+"])
    kind = d.STRUCTURE_KIND_043A.map({"1": "concrete", "2": "concrete", "3": "steel", "4": "steel",
                                     "5": "prestressed", "6": "prestressed", "7": "timber", "8": "masonry"}).fillna("other")
    owner = d.OWNER_022.map(lambda s: "state agency" if s == "01" else ("county/city/town" if s in ("02", "03", "04") else "other"))
    adt = pd.cut(d.ADT_029, [-1, 100, 1000, 10000, 1e9], labels=["<100", "100-1k", "1k-10k", ">10k"])
    rating = d.low.map(lambda r: "7-9 good" if r >= 7 else ("5-6 fair" if r >= 5 else "≤4 poor"))
    top_states = d.STATE_CODE_001.value_counts().index[:10]
    groups = {"age": age, "material": kind, "owner": owner, "ADT": adt, "rating": rating,
              "state(top10 by n)": d.STATE_CODE_001.where(d.STATE_CODE_001.isin(top_states))}
    rows = []
    for gname, g in groups.items():
        for lev, sub in d.groupby(g, observed=True):
            rows.append({"group": gname, "level": str(lev), "n": len(sub), "drops": int(sub.y.sum()),
                         "observed_rate": float(sub.y.mean()), "mean_predicted": float(sub.p.mean()),
                         "residual": float(sub.y.mean() - sub.p.mean()),
                         "recall_in_top_k": float(sub.top[sub.y == 1].mean()) if sub.y.sum() else np.nan})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "subgroup_residuals.csv"), index=False, encoding="utf-8-sig")
    log("saved subgroup residuals")

    # 5) demo file for demo.py — Iowa (state code 19), every re-inspected bridge of the test pair.
    #    p_action / rule_c = threshold-crossing model and rule C from decision_rolling.py (results/decision/scores_2024.pkl)
    sc = pd.read_pickle(os.path.join(P.RESULTS, "decision", f"scores_{P.TEST_PAIR}.pkl"))[["key", "p_y_cross", "y_cross", "rule3_y_cross"]]
    demo = d.merge(sc, on="key")
    demo = demo[demo.STATE_CODE_001 == "19"]
    pd.DataFrame({"structure": demo.key.str.split("|").str[1].values, "lowest_rating_2024": demo.low.astype(int).values,
                  "age": demo.AGE.values, "adt": demo.ADT_029.values, "interval_months": demo.INSPECT_FREQ_MONTHS_091.values,
                  "p_action": demo.p_y_cross.round(4).values, "rule_c": demo.rule3_y_cross.round(4).values,
                  "p_any_drop": demo.p.round(4).values, "lowest_rating_2025": demo.low_n.astype(int).values,
                  "crossed": demo.y_cross.values, "dropped": demo.y.values}
                 ).to_csv(os.path.join(OUT, "iowa_2024_scores.csv"), index=False)
    json.dump({"run": time.strftime("%Y-%m-%d %H:%M:%S"), "B": B, "k_test": k_te, "n_test": len(te),
               "states": int(len(ust)), "train_pairs": train_pairs, "xgb": xb, "mlp": mb, "logistic_C": 0.01},
              open(os.path.join(OUT, "run_info.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("done", OUT)


if __name__ == "__main__":
    main()
