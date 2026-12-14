# -*- coding: utf-8 -*-
"""
Which bridges does the model find beyond the strongest simple rule C (lowest rating + number of components at that rating + 10-year age band)? (2026-12-08)
  Inputs: results/decision/scores_{T}.pkl (model scores p_y · p_y_cross saved by decision_rolling.py, rule C threshold-crossing score rule3_y_cross)
        + data/cache/{year}.pkl (bridge attributes · validation pair needed to rebuild rule C) — read only
  Targets: y (drop of 1 or more) · y_cross (drop crossing the 7/6 · 5/4 · 4/3 threshold)
  Budgets: k12 = number of bridges on a 12-month interval that year (same as line 70 of decision_rolling.py) · k5 = 5% of test bridges
  Selection: the model takes the top k by score, the rule takes the top k by cell event rate. If scores tie at the cutoff, each tied bridge gets
        (remaining slots ÷ number tied) (= the expectation of the random tie-breaking in decision_rolling.py). So counts on the rule side can be fractional.
  Four groups (among actual events): caught by both · model only · rule only · missed by both
Output: results/decision/whom/ (csv, json) — existing files are not modified
Usage: python decision_whom.py
"""
import os, sys, json
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, BASE)
import pipeline as P                                     # only make_pair and COND are used (load_year may rewrite the cache, so it is not called)
SRC = os.path.join(P.RESULTS, "decision")
OUT = os.path.join(SRC, "whom"); os.makedirs(OUT, exist_ok=True)
TESTS = [2021, 2022, 2023, 2024]

# ---------------------------------------------------------------- 0) code tables
FIPS = {"01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE", "11": "DC", "12": "FL",
        "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME",
        "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
        "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI",
        "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI",
        "56": "WY", "66": "GU", "72": "PR", "78": "VI"}
KIND = {"1": "concrete", "2": "concrete", "3": "steel", "4": "steel", "5": "PSC", "6": "PSC", "7": "timber"}          # 43A material (simple/continuous merged)
TYPE = {"01": "slab", "02": "girder·beam", "03": "girder·beam", "04": "girder·beam", "22": "girder·beam", "05": "box", "06": "box",
        "21": "box", "07": "rigid frame", "09": "truss", "10": "truss", "11": "arch", "12": "arch", "19": "culvert"}       # 43B design type
OWNER = {"01": "state highway agency", "02": "county", "03": "town", "04": "city"}
COMP = {"DECK_COND_058": "deck", "SUPERSTRUCTURE_COND_059": "superstructure", "SUBSTRUCTURE_COND_060": "substructure", "CULVERT_COND_062": "culvert"}


def mmyy_to_month(s):
    """NBI inspection date MMYY (leading zero dropped) → month serial number"""
    s = s.astype(str).str.zfill(4); mm = pd.to_numeric(s.str[:-2], errors="coerce"); yy = pd.to_numeric(s.str[-2:], errors="coerce")
    return (2000 + yy) * 12 + mm


def cut(x, edges, labels):
    return pd.cut(x, edges, labels=labels, right=False).astype(object).where(x.notna(), "missing")


def attrs(m):
    """Attributes of test-pair bridges (from the year-T record · only the inspection interval uses the next inspection date)"""
    comp = m[P.COND].apply(pd.to_numeric, errors="coerce")
    a = pd.DataFrame({"key": m.key.values})
    a["rating"] = m.low.astype(int).astype(str).values
    a["n_components"] = comp.eq(m.low, axis=0).sum(axis=1).clip(lower=1).astype(str).values
    eq = comp.eq(m.low, axis=0)
    a["lowest_component"] = np.where(eq.sum(axis=1) > 1, "multiple", eq.idxmax(axis=1).map(COMP)).astype(object)
    srt = np.sort(comp.values, axis=1)                                   # NaN goes last
    second = np.where(np.isnan(srt[:, 1]), np.nan, srt[:, 1])
    gap = second - m.low.values
    a["gap_to_next"] = pd.Series(gap).map(lambda g: "component 1" if np.isnan(g) else ("0" if g == 0 else ("1" if g == 1 else "2+"))).values
    a["age"] = cut(m.AGE.reset_index(drop=True).clip(0, 150), [0, 20, 40, 60, 80, 151], ["0-19", "20-39", "40-59", "60-79", "80+"]).values
    a["material"] = m.STRUCTURE_KIND_043A.map(KIND).fillna("other").values
    a["type"] = m.STRUCTURE_TYPE_043B.map(TYPE).fillna("other").values
    a["state"] = m.STATE_CODE_001.map(FIPS).fillna(m.STATE_CODE_001).values
    a["owner"] = m.OWNER_022.map(OWNER).fillna("other").values
    a["traffic"] = cut(m.ADT_029.reset_index(drop=True), [0, 100, 1000, 10000, 50000, 1e9], ["<100", "100-999", "1k-10k", "10k-50k", "50k+"]).values
    f = m.INSPECT_FREQ_MONTHS_091.reset_index(drop=True)
    a["designated_interval"] = np.select([f <= 12, f <= 24, f.notna()], ["12 months or less", "13-24months", "25+ months"], "missing")
    iv = (mmyy_to_month(m.DATE_OF_INSPECT_090_n) - mmyy_to_month(m.DATE_OF_INSPECT_090)).reset_index(drop=True)
    a["actual_interval"] = np.select([iv <= 13, iv <= 30, iv.notna()], ["13 months or less", "14-30months", "31+ months"], "missing")
    pc = m.PREV_CHANGE.reset_index(drop=True)
    a["previous_change"] = np.select([pc < 0, pc == 0, pc > 0], ["previous drop", "unchanged", "previous rise"], "no previous record")
    a["AGE"] = m.AGE.values; a["ADT"] = m.ADT_029.values; a["gap_mo"] = iv.values; a["length_m"] = m.STRUCTURE_LEN_MT_049.values
    a["low_num"] = m.low.values
    return a


ATTR = ["rating", "n_components", "lowest_component", "gap_to_next", "age", "material", "type", "state", "owner", "traffic", "designated_interval", "actual_interval", "previous_change"]
NUM = ["AGE", "ADT", "gap_mo", "length_m", "low_num"]


# ---------------------------------------------------------------- 1) rule C (same formula as lines 38–46 of decision_rolling.py + cell names)
def cell_rule(va, te, tg, keys, min_n=200):
    out = pd.Series(np.nan, index=te.index); cell = pd.Series(None, index=te.index, dtype=object)
    for j in range(len(keys), 0, -1):
        g = va.groupby(keys[:j])[tg].agg(["mean", "size"]).reset_index()
        g = g[g["size"] >= (min_n if j > 1 else 1)].drop(columns="size")
        v = te[keys[:j]].merge(g, on=keys[:j], how="left")["mean"].values
        nm = te[keys[:j]].astype(str).agg("/".join, axis=1).values
        fill = out.isna() & pd.notna(v)
        cell = cell.where(~fill, pd.Series(nm, index=te.index)); out = out.where(out.notna(), pd.Series(v, index=te.index))
    return out.fillna(0).values, cell.fillna("none").values


def select_w(s, k):
    """Selection weights for the top k. Ties at the cutoff share (remaining slots ÷ number tied)"""
    s = np.asarray(s, float); thr = np.sort(s)[::-1][k - 1]
    gt, eq = s > thr, s == thr
    return gt.astype(float) + eq * ((k - gt.sum()) / eq.sum())


def wmedian(x, w):
    x = np.asarray(x, float); w = np.asarray(w, float); ok = ~np.isnan(x) & (w > 0)
    if not ok.any(): return np.nan
    o = np.argsort(x[ok]); cw = np.cumsum(w[ok][o])
    return float(x[ok][o][np.searchsorted(cw, cw[-1] / 2)])


# ---------------------------------------------------------------- 2) rebuild the pairs (cache is read only)
years = {yv: pd.read_pickle(os.path.join(P.CACHE, f"{yv}.pkl")) for yv in range(2019, 2026)}
P.log("years read", sorted(years))


def pair(yv):
    m = P.make_pair(yv, years)
    m["y_cross"] = (((m.low >= 7) & (m.low_n <= 6)) | ((m.low >= 5) & (m.low_n <= 4)) | ((m.low >= 4) & (m.low_n <= 3))).astype("int8")
    comp = m[P.COND].apply(pd.to_numeric, errors="coerce")
    m["n_at_low"] = comp.eq(m.low, axis=0).sum(axis=1).clip(lower=1)
    m["age_bin"] = (m.AGE.clip(0, 100) // 10).fillna(-1)
    return m.reset_index(drop=True)


# ---------------------------------------------------------------- 3) for each test year
counts, prof, nums, cells, cross, checks = [], [], [], [], [], {}
KEYS = ["low", "n_at_low", "age_bin"]
for T in TESTS:
    va, te = pair(T - 1), pair(T)
    sc = pd.read_pickle(os.path.join(SRC, f"scores_{T}.pkl"))
    assert len(sc) == len(te) and set(sc.key) == set(te.key), f"{T}: score file and rebuilt test pair differ"
    te = te.merge(sc[["key", "p_y", "p_y_cross", "rule3_y_cross"]], on="key", how="left")
    A = attrs(te)
    n = len(te); K = {"k12": int((te.INSPECT_FREQ_MONTHS_091 <= 12).sum()), "k5": int(n * .05)}
    for tg in ("y", "y_cross"):
        rule, cell = cell_rule(va, te, tg, KEYS)
        if tg == "y_cross":                                               # cross-check: same as the saved rule C score?
            checks[f"{T}_rule3_y_cross_max_diff"] = float(np.nanmax(np.abs(rule - te.rule3_y_cross.values)))
        yt = te[tg].values.astype(float); pm = te[f"p_{tg}"].values
        for bn, k in K.items():
            wm, wr = select_w(pm, k), select_w(rule, k)
            g = {"both": yt * wm * wr, "model_only": yt * wm * (1 - wr), "rule_only": yt * (1 - wm) * wr, "both_missed": yt * (1 - wm) * (1 - wr)}
            c = {"test_pair": T, "target": tg, "budget": bn, "n": n, "events": int(yt.sum()), "k": k,
                 "model_caught": float((yt * wm).sum()), "ruleC_caught": float((yt * wr).sum()), **{k_: float(v.sum()) for k_, v in g.items()},
                 "selected_overlap": float((wm * wr).sum()), "model_only_selected": float((wm * (1 - wr)).sum()), "rule_only_selected": float((wr * (1 - wm)).sum())}
            c["model_only_selected_hit_rate"] = c["model_only"] / c["model_only_selected"]; c["rule_only_selected_hit_rate"] = c["rule_only"] / c["rule_only_selected"]
            c["overlap_hit_rate"] = c["both"] / c["selected_overlap"]; c["net_gain"] = c["model_only"] - c["rule_only"]; c["model/ruleC"] = c["model_caught"] / c["ruleC_caught"]
            counts.append(c)
            # 3-1) by attribute: events · count per group · number selected · precision · recall
            D = A.assign(y=yt, wm=wm, wr=wr, **g)
            for at in ATTR:
                s = D.groupby(at).agg(bridges=("y", "size"), events=("y", "sum"), model_selected=("wm", "sum"), rule_selected=("wr", "sum"),
                                      both=("both", "sum"), model_only=("model_only", "sum"), rule_only=("rule_only", "sum"), both_missed=("both_missed", "sum")).reset_index()
                s = s.rename(columns={at: "category"}); s.insert(0, "attribute", at)
                s["model_caught"] = s.both + s.model_only; s["rule_caught"] = s.both + s.rule_only; s["net_gain"] = s.model_only - s.rule_only
                s["net_gain_fraction"] = s.net_gain / c["net_gain"]
                s["model_recall"] = s.model_caught / s.events; s["rule_recall"] = s.rule_caught / s.events
                s["event_rate"] = s.events / s.bridges
                s["model_hit_rate"] = s.model_caught / s.model_selected.replace(0, np.nan); s["rule_hit_rate"] = s.rule_caught / s.rule_selected.replace(0, np.nan)
                s["model_only_group_share"] = s.model_only / c["model_only"]; s["rule_only_group_share"] = s.rule_only / c["rule_only"]; s["all_events_share"] = s.events / c["events"]
                s.insert(0, "budget", bn); s.insert(0, "target", tg); s.insert(0, "test_pair", T); prof.append(s)
            # 3-1b) rating × type cross-table (which rating/type the bridges picked by the model outside the rule belong to)
            x = D.groupby(["rating", "type"]).agg(bridges=("y", "size"), events=("y", "sum"), model_selected=("wm", "sum"), rule_selected=("wr", "sum"),
                                               model_only=("model_only", "sum"), rule_only=("rule_only", "sum"), both=("both", "sum")).reset_index()
            x = x[(x.model_selected > 0) | (x.rule_selected > 0)]
            x.insert(0, "budget", bn); x.insert(0, "target", tg); x.insert(0, "test_pair", T); cross.append(x)
            # 3-2) weighted median of numeric attributes
            for gn, w in list(g.items()) + [("all_events", yt)]:
                nums.append({"test_pair": T, "target": tg, "budget": bn, "group": gn, "count": float(w.sum()), **{f"median_{v}": wmedian(D[v], w) for v in NUM}})
            # 3-3) breakdown by rule C cell: cells fully selected by the rule · cutoff cells · cells not selected
            grp = np.select([wr >= 1 - 1e-12, wr > 0], ["cells fully chosen by rule", "boundary cells(partly)"], "cells not chosen by rule")
            E = pd.DataFrame({"cell_group": grp, "y": yt, "wm": wm, "wr": wr, "my": yt * wm, "ry": yt * wr, "cell": cell})
            e = E.groupby("cell_group").agg(n_cells=("cell", "nunique"), bridges=("y", "size"), events=("y", "sum"), rule_selected=("wr", "sum"), rule_caught=("ry", "sum"),
                                     model_selected=("wm", "sum"), model_caught=("my", "sum")).reset_index()
            e["rule_hit_rate"] = e.rule_caught / e.rule_selected.replace(0, np.nan); e["model_hit_rate"] = e.model_caught / e.model_selected.replace(0, np.nan)
            e["model-rule_caught"] = e.model_caught - e.rule_caught
            e.insert(0, "budget", bn); e.insert(0, "target", tg); e.insert(0, "test_pair", T); cells.append(e)
            P.log(f"{T} {tg} {bn}: k {k:,} · model {c['model_caught']:.0f} · ruleC {c['ruleC_caught']:.1f} · model_only {c['model_only']:.0f} · rule_only {c['rule_only']:.1f} · both {c['both']:.0f}")
    del va, te, A

C = pd.DataFrame(counts); PR = pd.concat(prof, ignore_index=True); NU = pd.DataFrame(nums); CE = pd.concat(cells, ignore_index=True)

# ---------------------------------------------------------------- 4) cross-check against decision_rolling.py results (k12)
rs = pd.read_csv(os.path.join(SRC, "rolling_summary.csv"))
chk = C[C.budget == "k12"].merge(rs[["test_pair", "target", "k", "model_caught", "rating+n_components+age_caught"]], on=["test_pair", "target"], suffixes=("", "_rolling"))
for _, r in chk.iterrows():
    checks[f"{r.test_pair}_{r.target}_k_equal"] = bool(r.k == r.k_rolling)
    checks[f"{r.test_pair}_{r.target}_model_caught_diff"] = float(r.model_caught - r.model_caught_rolling)
    checks[f"{r.test_pair}_{r.target}_ruleCcaught_diff(rolling: random 10-draw mean)"] = float(r.ruleC_caught - r["rating+n_components+age_caught"])

# ---------------------------------------------------------------- 5) consistency over four years: in how many years the sign of net gain / recall difference agrees per category
PR["recall_diff"] = PR.model_recall - PR.rule_recall
piv = PR.pivot_table(index=["target", "budget", "attribute", "category"], columns="test_pair", values=["net_gain", "net_gain_fraction", "recall_diff", "events"], aggfunc="first")
piv.columns = [f"{a}_{b}" for a, b in piv.columns]; piv = piv.reset_index()
ni = [f"net_gain_{t}" for t in TESTS]; rd = [f"recall_diff_{t}" for t in TESTS]; sh = [f"net_gain_fraction_{t}" for t in TESTS]
piv["net_gain_positive_years"] = (piv[ni] > 0).sum(axis=1); piv["net_gain_negative_years"] = (piv[ni] < 0).sum(axis=1)
piv["recall_diff_positive_years"] = (piv[rd] > 0).sum(axis=1)
piv["net_gain_mean"] = piv[ni].mean(axis=1); piv["net_gain_fraction_mean"] = piv[sh].mean(axis=1); piv["recall_diff_mean"] = piv[rd].mean(axis=1)
piv["net_gain_fraction_min"] = piv[sh].min(axis=1); piv["net_gain_fraction_max"] = piv[sh].max(axis=1)

# ---------------------------------------------------------------- 6) precision within category: is model precision higher in categories where both sides select 100 or more?
PC = PR[(PR.attribute != "state") & (PR.model_selected >= 100) & (PR.rule_selected >= 100)].copy()
PC["model_more_precise"] = PC.model_hit_rate > PC.rule_hit_rate
pcs = PC.groupby(["target", "budget", "test_pair"]).agg(compared_category=("model_more_precise", "size"), model_more_precise=("model_more_precise", "sum")).reset_index()
PC[["test_pair", "target", "budget", "attribute", "category", "model_selected", "rule_selected", "model_hit_rate", "rule_hit_rate", "model_more_precise"]].to_csv(
    os.path.join(OUT, "whom_precision_compare.csv"), index=False, encoding="utf-8-sig")
pcs.to_csv(os.path.join(OUT, "whom_precision_compare_summary.csv"), index=False, encoding="utf-8-sig")
pd.concat(cross, ignore_index=True).to_csv(os.path.join(OUT, "whom_grade_type.csv"), index=False, encoding="utf-8-sig")

C.to_csv(os.path.join(OUT, "whom_counts.csv"), index=False, encoding="utf-8-sig")
PR.to_csv(os.path.join(OUT, "whom_profile.csv"), index=False, encoding="utf-8-sig")
NU.to_csv(os.path.join(OUT, "whom_numeric_median.csv"), index=False, encoding="utf-8-sig")
CE.to_csv(os.path.join(OUT, "whom_rule_cells.csv"), index=False, encoding="utf-8-sig")
piv.to_csv(os.path.join(OUT, "whom_consistency.csv"), index=False, encoding="utf-8-sig")
with open(os.path.join(OUT, "whom_checks.json"), "w", encoding="utf-8") as f:
    json.dump(checks, f, ensure_ascii=False, indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
P.log("\n" + C.round(3).to_string(index=False))
P.log(json.dumps(checks, ensure_ascii=False, indent=1))
P.log("done")
