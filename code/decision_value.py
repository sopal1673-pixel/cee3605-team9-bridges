# -*- coding: utf-8 -*-
"""
Value of the predicted ranking when used to set inspection priority (2026-12-08)
  1) score  : build the score table for the test pair (2024→2025) — XGB (average of 3 seeds) + NBI impact items (deck area · ADT · detour length · NHS)
  2) analyze: for each budget k and each ordering (model · proxies for conventional practice · random), drops and impact captured, the number of inspections needed to capture the same count,
              calibration (predicted probability vs observed), decision curve (net benefit)
Output: results/decision/
Usage: python decision_value.py score | analyze
"""
import os, sys, zipfile, json
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import pipeline as P

OUT = os.path.join(P.RESULTS, "decision")
os.makedirs(OUT, exist_ok=True)
XGB_P = dict(max_depth=8, learning_rate=0.05, min_child_weight=20, scale_pos_weight=1)
SEEDS = [0, 1, 2]
EXTRA = ["DETOUR_KILOS_019", "DECK_AREA", "HIGHWAY_SYSTEM_104", "TOTAL_IMP_COST_096",
         "BRIDGE_IMP_COST_094", "YEAR_OF_IMP_097", "OPEN_CLOSED_POSTED_041"]
SCORED = os.path.join(OUT, "test_scored.pkl")


def read_extra(y):
    z = zipfile.ZipFile(os.path.join(P.DATA, f"{y}.zip")); name = z.namelist()[0]
    use = ["STATE_CODE_001", "STRUCTURE_NUMBER_008", "RECORD_TYPE_005A"] + EXTRA
    df = pd.read_csv(z.open(name), usecols=lambda c: c.strip("'\" ") in use, dtype=str,
                     encoding="latin1", quotechar="'")
    df.columns = [c.strip("'\" ") for c in df.columns]
    df = df.apply(lambda s: s.str.strip())
    df = df[df.RECORD_TYPE_005A == "1"].copy()
    df["key"] = df.STATE_CODE_001 + "|" + df.STRUCTURE_NUMBER_008
    for c in EXTRA:
        if c not in ("HIGHWAY_SYSTEM_104", "OPEN_CLOSED_POSTED_041"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.drop_duplicates("key")[["key"] + EXTRA]


def score():
    years = {y: P.load_year(y) for y in range(2019, 2026)}
    d = pd.concat([P.make_pair(y, years) for y in [2020, 2021, 2022, 2023, 2024]], ignore_index=True)
    tr = d[d.pair.isin([2020, 2021, 2022])].reset_index(drop=True)
    va = d[d.pair == 2023].reset_index(drop=True)
    te = d[d.pair == 2024].reset_index(drop=True)
    enc = P.Encoder().fit(tr)
    Xtr, Xva, Xte = enc.xgb(tr), enc.xgb(va), enc.xgb(te)
    ss, sv = [], []
    for sd in SEEDS:
        m = P.fit_xgb(Xtr, tr.y.values, Xva, va.y.values, {**XGB_P, "random_state": sd})
        ss.append(m.predict_proba(Xte)[:, 1]); sv.append(m.predict_proba(Xva)[:, 1])
        P.log(f"seed{sd}: trees {m.best_iteration + 1} · test PR-AUC {P.metrics(te.y.values, ss[-1], 1000)['PR_AUC']:.4f}")
    te["score"] = np.mean(ss, axis=0)
    va["score"] = np.mean(sv, axis=0)
    te = te.merge(read_extra(2024), on="key", how="left")
    keep = ["key", "STATE_CODE_001", "low", "low_n", "y", "y_poor", "score", "AGE", "INSPECT_FREQ_MONTHS_091",
            "ADT_029", "PERCENT_ADT_TRUCK_109", "STRUCTURE_LEN_MT_049", "DECK_WIDTH_MT_052",
            "DATE_OF_INSPECT_090", "DATE_OF_INSPECT_090_n"] + EXTRA
    te[keep].to_pickle(SCORED)
    va[["key", "y", "score"]].to_pickle(os.path.join(OUT, "val_scored.pkl"))
    P.log(f"saved {SCORED} · test {len(te):,} · drop {te.y.mean():.4f}")


def analyze():
    from sklearn.metrics import average_precision_score, brier_score_loss
    t = pd.read_pickle(SCORED).reset_index(drop=True)
    n = len(t); y = t.y.values.astype(float)
    area = t.DECK_AREA.fillna(0).clip(lower=0).values
    adt = t.ADT_029.fillna(0).clip(lower=0).values
    det = t.DETOUR_KILOS_019.fillna(0).clip(lower=0).values          # 199 = 199 km or more (top code)
    vkm = adt * det                                                   # extra daily travel if the bridge is closed (vehicle-km/day)
    nhs = (t.HIGHWAY_SYSTEM_104 == "1").values.astype(float)
    rng = np.random.default_rng(0)
    info = {"n": n, "drops": int(y.sum()), "base_rate": float(y.mean()),
            "PR_AUC": float(average_precision_score(y, t.score)),
            "deck_area_missing": float(t.DECK_AREA.isna().mean()), "deck_area_zero": float((area == 0).mean()),
            "detour_missing": float(t.DETOUR_KILOS_019.isna().mean()), "detour_zero": float((det == 0).mean()),
            "detour_199": float((det >= 199).mean()), "adt_zero": float((adt == 0).mean()), "nhs_share": float(nhs.mean())}
    k12 = int((t.INSPECT_FREQ_MONTHS_091 <= 12).sum())
    info["k_12month"] = k12

    p = t.score.values
    orders = {                                   # larger value = earlier
        "model(XGBoost)": p,
        "lower rating first(worst-first)": -t.low.values,
        "higher rating first(B2)": t.low.values,
        "oldest first": t.AGE.fillna(-1).values,
        "shortest current inspection interval first": -t.INSPECT_FREQ_MONTHS_091.fillna(999).values,
        "largest deck area first": area,
        "highest traffic first": adt,
        "model x deck area": p * area,
        "model x traffic": p * adt,
        "model x detour": p * vkm,
        "longest detour first": vkm,
    }
    ks = {"1%": int(n * .01), "2%": int(n * .02), "5%": int(n * .05), "k12": k12, "10%": int(n * .10), "20%": int(n * .20)}
    tot = {"drops": y.sum(), "area": (y * area).sum(), "adt": (y * adt).sum(), "vkm": (y * vkm).sum(),
           "poor": t.y_poor.sum(), "nhs_drops": (y * nhs).sum()}
    info["totals"] = {k: float(v) for k, v in tot.items()}

    def order_idx(s):
        return np.lexsort((rng.random(n), -s))

    rows, eq = [], []
    REPS = 20
    cum_model = None
    for name, s in list(orders.items()) + [("random", None)]:
        acc = {kn: {m: [] for m in tot} for kn in ks}; need = {kn: [] for kn in ks}
        for _ in range(REPS if (s is None or pd.Series(s).nunique() < n / 10) else 1):
            o = rng.permutation(n) if s is None else order_idx(s)
            cy = np.cumsum(y[o])
            if name == "model(XGBoost)":
                cum_model = cy
            for kn, k in ks.items():
                top = o[:k]
                acc[kn]["drops"].append(y[top].sum()); acc[kn]["area"].append((y * area)[top].sum())
                acc[kn]["adt"].append((y * adt)[top].sum()); acc[kn]["vkm"].append((y * vkm)[top].sum())
                acc[kn]["poor"].append(t.y_poor.values[top].sum()); acc[kn]["nhs_drops"].append((y * nhs)[top].sum())
                if cum_model is not None:                             # how many inspections to capture what the model captures at k?
                    target = cum_model[k - 1]
                    j = np.searchsorted(cy, target)
                    need[kn].append(j + 1 if j < n else np.nan)
        for kn, k in ks.items():
            r = {"order": name, "budget": kn, "k": k}
            for m in tot:
                v = float(np.mean(acc[kn][m])); r[f"{m}_caught"] = v; r[f"{m}_share"] = v / float(tot[m]) if tot[m] else np.nan
            r["precision"] = r["drops_caught"] / k
            r["same_count_needed_inspections"] = float(np.nanmean(need[kn])) if need[kn] else np.nan
            rows.append(r)
    res = pd.DataFrame(rows)
    res["model_vs_extra_inspections"] = res["same_count_needed_inspections"] - res["k"]
    res.to_csv(os.path.join(OUT, "capture_by_order.csv"), index=False, encoding="utf-8-sig")

    # calibration: observed drop rate by decile of predicted probability
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"decile": q, "p": p, "y": y}).groupby("decile").agg(n=("y", "size"), pred_mean=("p", "mean"), actual_drop_rate=("y", "mean")).reset_index()
    cal.to_csv(os.path.join(OUT, "calibration_decile.csv"), index=False, encoding="utf-8-sig")
    info["brier"] = float(brier_score_loss(y, p)); info["brier_base"] = float(brier_score_loss(y, np.full(n, y.mean())))

    # decision curve: net benefit per bridge (in true-positive units) at threshold probability t = cost of a wasted inspection / (cost of a wasted inspection + loss from a miss)
    dc = []
    for thr in [0.02, 0.03, 0.05, 0.0625, 0.08, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        w = thr / (1 - thr)
        act = p >= thr
        nb_m = (y[act].sum() - w * (1 - y[act]).sum()) / n
        nb_all = (y.sum() - w * (n - y.sum())) / n
        dc.append({"threshold_prob": thr, "cost_ratio(miss/false_inspection)": (1 - thr) / thr, "act_n_bridges": int(act.sum()),
                   "act_share": float(act.mean()), "caught_drop": int(y[act].sum()), "precision": float(y[act].mean()) if act.any() else np.nan,
                   "net_benefit_model": nb_m, "net_benefit_act_all": nb_all, "net_benefit_do_nothing": 0.0,
                   "model-best_alternative": nb_m - max(nb_all, 0.0)})
    pd.DataFrame(dc).to_csv(os.path.join(OUT, "decision_curve.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(OUT, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    P.log(json.dumps(info, ensure_ascii=False, indent=1))
    show = res[res.budget.isin(["5%", "k12", "20%"])][["order", "budget", "k", "drops_caught", "drops_share", "area_share", "adt_share", "vkm_share", "poor_share", "nhs_drops_share", "precision", "same_count_needed_inspections"]]
    P.log("\n" + show.round(4).to_string(index=False))
    P.log("\n" + cal.round(4).to_string(index=False))
    P.log("\n" + pd.DataFrame(dc).round(5).to_string(index=False))


if __name__ == "__main__":
    {"score": score, "analyze": analyze}[sys.argv[1]]()
