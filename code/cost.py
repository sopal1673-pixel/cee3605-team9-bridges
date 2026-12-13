# -*- coding: utf-8 -*-
"""What the two decisions are worth in inspections and dollars (report Section 6.1 and Section 7). Uses saved scores only; no model is re-trained.
Run after decision_rolling.py and extension.py (about 10 min on a laptop CPU, most of it the bootstrap).

A. Early-inspection order: at each test year's budget k, how many inspections would rule C (or rule A) need to find as many
   events as the model finds at k? Rules are rebuilt exactly as in decision_rolling.py (cell event rates in the validation pair).
   Expected captures under random tie-breaking are computed exactly (linear inside a tie group).
B. 48-month extension: inside the Method 1 pool, extend by model order until EITHER event (poor entry, drop below 6) has as many
   late findings as the rating floor 7 -> extra bridge-inspections extended with no more late findings of either kind.
   National cut and state-by-state cut; state-cluster bootstrap; broad (m1) and FHWA-memo (m1s) Method 1 lists.
   This cut uses the test-year outcomes (ex post). C. The same cut placed in advance: threshold set on the validation pair, applied to the test pair.
Costs: $2,000 per bridge inspection (87 FR 27396, regulatory impact analysis average); $800-1,200 per routine inspection
   (ACEC-INDOT Bridge Inspection Committee minutes No. 7, 2010, Indiana) as a low case.
Output: results/cost/cost_summary.json, cost_q1_by_year.csv, cost_q2_by_year.csv, cost_q2_advance_by_year.csv"""
import os, sys, json
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, BASE)
import pipeline as P
OUT = os.path.join(P.RESULTS, "cost"); os.makedirs(OUT, exist_ok=True)
DEC = os.path.join(P.RESULTS, "decision"); EXT = os.path.join(P.RESULTS, "extension")
TESTS = (2021, 2022, 2023, 2024); NBOOT = 2000
COSTS = {"fhwa_avg_2000": 2000.0, "routine_low_800": 800.0, "routine_high_1200": 1200.0}


# ------------------------------------------------------------------ helpers
def expected_curve(score, y):
    """Expected cumulative captures for every budget 0..n when ties are broken at random.
    Returns arrays (n_sorted_boundaries, cum_pos_at_boundaries) of the tie groups, ordered by score descending."""
    d = pd.DataFrame({"s": score, "y": y}).groupby("s", sort=True)["y"].agg(["size", "sum"]).iloc[::-1]
    return np.concatenate([[0], d["size"].cumsum().values]), np.concatenate([[0.0], d["sum"].cumsum().values.astype(float)])


def captured_at(bn, bp, k):
    i = np.searchsorted(bn, k, side="right") - 1
    if i >= len(bn) - 1: return bp[-1]
    return bp[i] + (k - bn[i]) * (bp[i + 1] - bp[i]) / (bn[i + 1] - bn[i])


def budget_needed(bn, bp, target):
    """Smallest budget whose expected captures reach target (linear inside the tie group)."""
    if target > bp[-1] + 1e-9: return np.nan
    i = np.searchsorted(bp, target, side="left")
    if i == 0: return 0.0
    if bp[i] == bp[i - 1]: return float(bn[i])
    return bn[i - 1] + (target - bp[i - 1]) * (bn[i] - bn[i - 1]) / (bp[i] - bp[i - 1])


# ------------------------------------------------------------------ A. early-inspection order
def part_a():
    years = {yv: P.load_year(yv) for yv in range(2016, 2026)}        # same years as decision_rolling.py
    pairs = {}
    for yv in range(2020, 2025):
        m = P.make_pair(yv, years)
        m["y_cross"] = (((m.low >= 7) & (m.low_n <= 6)) | ((m.low >= 5) & (m.low_n <= 4)) | ((m.low >= 4) & (m.low_n <= 3))).astype("int8")
        comp = m[["DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060", "CULVERT_COND_062"]].apply(pd.to_numeric, errors="coerce")
        m["n_at_low"] = comp.eq(m.low, axis=0).sum(axis=1).clip(lower=1)
        m["age_bin"] = (m.AGE.clip(0, 100) // 10).fillna(-1)
        pairs[yv] = m

    def cell_rule(va, te, tg, keys, min_n=200):                      # identical to decision_rolling.py
        out = pd.Series(np.nan, index=te.index)
        for j in range(len(keys), 0, -1):
            g = va.groupby(keys[:j])[tg].agg(["mean", "size"]).reset_index()
            g = g[g["size"] >= (min_n if j > 1 else 1)].drop(columns="size")
            v = te[keys[:j]].merge(g, on=keys[:j], how="left")["mean"].values
            out = out.where(out.notna(), pd.Series(v, index=te.index))
        return out.fillna(0).values

    rows = []
    for T in TESTS:
        S = pd.read_pickle(os.path.join(DEC, f"scores_{T}.pkl"))
        va0, te0 = pairs[T - 1], pairs[T]
        for tg in ("y", "y_cross", "y_poor"):
            va, te = (va0[va0.low >= 5], te0[te0.low >= 5]) if tg == "y_poor" else (va0, te0)
            va, te = va.reset_index(drop=True), te.reset_index(drop=True)
            s = te[["key"]].merge(S[["key", f"p_{tg}"]], on="key", how="left")[f"p_{tg}"].values
            assert np.isfinite(s).all(), "model score missing"
            yt = te[tg].values.astype(float); n = len(te)
            k = int((te0.INSPECT_FREQ_MONTHS_091 <= 12).sum()) if tg != "y_poor" else int(n * .05)
            model_found = float(yt[np.argsort(-s, kind="stable")[:k]].sum())
            r = {"T": T, "target": tg, "n": n, "events": int(yt.sum()), "k": k, "model_found": model_found}
            rules = {"rule_A": te.low.map(va.groupby("low")[tg].mean()).fillna(0).values,
                     "rule_C": cell_rule(va, te, tg, ["low", "n_at_low", "age_bin"])}
            for nm, sc in rules.items():
                bn, bp = expected_curve(sc, yt)
                need = budget_needed(bn, bp, model_found)
                r[f"{nm}_found_at_k"] = float(captured_at(bn, bp, k))
                r[f"{nm}_budget_needed"] = need
                r[f"{nm}_extra_inspections"] = need - k
                r[f"{nm}_extra_share"] = (need - k) / k
            rows.append(r); print(json.dumps(r, ensure_ascii=False))
    A = pd.DataFrame(rows); A.to_csv(os.path.join(OUT, "cost_q1_by_year.csv"), index=False, encoding="utf-8-sig")
    return A


# ------------------------------------------------------------------ B. 48-month extension
def m1(d, strict=False):                                             # identical to extension.py
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    cond = d.low >= 6
    chan = d.CHANNEL_COND_061.isin(["6", "7", "8", "9", "N"])
    load = num("INVENTORY_RATING_066") >= 32.4
    clr = (num("VERT_CLR_OVER_MT_053") >= 4.20) & ((d.VERT_CLR_UND_REF_054A != "H") | (num("VERT_CLR_UND_054B") >= 4.20))
    kinds, types, scour = ((["2", "3", "4", "5"], ["01", "02", "05"], ["5", "8"]) if strict else
                           (["1", "2", "3", "4", "5", "6"], ["01", "02", "04", "05", "07", "19"], ["5", "8", "9", "N"]))
    main = d.STRUCTURE_KIND_043A.isin(kinds) & d.STRUCTURE_TYPE_043B.isin(types)
    appr = (d.APPR_KIND_044A.isin(["0"]) & d.APPR_TYPE_044B.isin(["00"])) | (d.APPR_KIND_044A.isin(kinds) & d.APPR_TYPE_044B.isin(types))
    return cond & chan & load & clr & main & appr & d.SCOUR_CRITICAL_113.isin(scour)


def load(T, split="test"):                                         # extension.py's scores; validation rows use the previous year's fields
    yr = T if split == "test" else T - 1
    a = pd.read_pickle(os.path.join(EXT, f"scores_{T}.pkl")); a = a[a.split == split]
    a = a.drop(columns=["SCOUR_CRITICAL_113", "STRUCTURE_KIND_043A", "STRUCTURE_TYPE_043B"])
    a = a.merge(pd.read_pickle(os.path.join(EXT, f"m1_fields_{yr}.pkl")), on="key", how="left")
    return a[(a.INSPECT_FREQ_MONTHS_091 == 24) & (a.low >= 5)].reset_index(drop=True)


def no_worse_cut(E, score, w=None, o=None):
    """Extend by model order (lowest risk first) while late poor entries <= floor 7's AND late drops below 6 <= floor 7's."""
    w = np.ones(len(E)) if w is None else w
    r7 = E.low.values >= 7
    yp, ye = E.y_poor.values * w, E.y_elig.values * w
    n7, p7, e7 = (w * r7).sum(), (yp * r7).sum(), (ye * r7).sum()
    o = np.argsort(E[score].values, kind="stable") if o is None else o
    cn, cp, ce = np.cumsum(w[o]), np.cumsum(yp[o]), np.cumsum(ye[o])
    ok = (cp <= p7) & (ce <= e7)
    bad = np.flatnonzero(~ok)
    j = (bad[0] - 1) if len(bad) else len(cn) - 1                     # last position before the first violation
    n_ext = cn[j] if j >= 0 else 0.0
    return dict(n7=n7, poor7=p7, elig7=e7, n_model=n_ext, poor_model=cp[j] if j >= 0 else 0.0,
                elig_model=ce[j] if j >= 0 else 0.0, extra=n_ext - n7)


def within_state(E, score):
    out = {"n7": 0.0, "n_model": 0.0, "poor7": 0.0, "poor_model": 0.0, "elig7": 0.0, "elig_model": 0.0}
    for _, g in E.groupby("STATE_CODE_001"):
        r = no_worse_cut(g.reset_index(drop=True), score)
        for k in out: out[k] += r[k]
    out["extra"] = out["n_model"] - out["n7"]
    return out


def part_b():
    pools = {}
    for T in TESTS:
        te = load(T); te["m1"] = m1(te); te["m1s"] = m1(te, strict=True); pools[T] = te
    res, rows = {}, []
    for col in ("m1", "m1s"):
        Es = [pools[T][pools[T][col]].reset_index(drop=True) for T in TESTS]
        states = sorted(set().union(*[set(E.STATE_CODE_001) for E in Es]))
        idx = [E.STATE_CODE_001.map({s: i for i, s in enumerate(states)}).values for E in Es]
        for sc in ("p_y_elig", "p_y_poor"):
            od = [np.argsort(E[sc].values, kind="stable") for E in Es]
            nat = [no_worse_cut(E, sc, o=o) for E, o in zip(Es, od)]
            ws = [within_state(E, sc) for E in Es]
            for T, a, b in zip(TESTS, nat, ws):
                rows.append({"pool": col, "score": sc, "T": T, **{f"national_{k}": v for k, v in a.items()},
                             **{f"within_{k}": v for k, v in b.items()}})
            rng = np.random.default_rng(0); B = []
            for _ in range(NBOOT):
                cnt = np.bincount(rng.integers(0, len(states), len(states)), minlength=len(states)).astype(float)
                B.append(sum(no_worse_cut(E, sc, cnt[ix], o)["extra"] for E, ix, o in zip(Es, idx, od)))
            key = f"{col}|{sc}"
            res[key] = {"n7_4yr": float(sum(a["n7"] for a in nat)),
                        "national_extra_4yr": float(sum(a["extra"] for a in nat)),
                        "national_extra_4yr_ci": np.percentile(B, [2.5, 97.5]).tolist(),
                        "national_extra_by_year": [float(a["extra"]) for a in nat],
                        "within_extra_4yr": float(sum(b["extra"] for b in ws)),
                        "within_extra_by_year": [float(b["extra"]) for b in ws],
                        "national_late_poor": [float(sum(a["poor7"] for a in nat)), float(sum(a["poor_model"] for a in nat))],
                        "national_late_below6": [float(sum(a["elig7"] for a in nat)), float(sum(a["elig_model"] for a in nat))],
                        "within_late_poor": [float(sum(b["poor7"] for b in ws)), float(sum(b["poor_model"] for b in ws))],
                        "within_late_below6": [float(sum(b["elig7"] for b in ws)), float(sum(b["elig_model"] for b in ws))]}
            print(key, json.dumps(res[key]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "cost_q2_by_year.csv"), index=False, encoding="utf-8-sig")
    return res


# ------------------------------------------------------------------ C. the same cut placed in advance
def part_c():
    """Place the no-worse cut on the validation pair (score threshold), apply it to the test pair."""
    rows = []
    for T in TESTS:
        V = load(T, "val"); V = V[m1(V)].reset_index(drop=True)
        E = load(T); E = E[m1(E)].reset_index(drop=True)
        rv = no_worse_cut(V, "p_y_elig")
        n = int(rv["n_model"]); thr = np.sort(V.p_y_elig.values, kind="stable")[n - 1] if n > 0 else -np.inf
        r7 = E.low.values >= 7; sel = E.p_y_elig.values <= thr
        rows.append({"T": T, "val_n7": float(rv["n7"]), "val_n_cut": float(rv["n_model"]), "threshold": float(thr),
                     "test_n7": int(r7.sum()), "test_poor7": int(E.y_poor.values[r7].sum()), "test_below6_7": int(E.y_elig.values[r7].sum()),
                     "test_n_cut": int(sel.sum()), "test_poor_cut": int(E.y_poor.values[sel].sum()), "test_below6_cut": int(E.y_elig.values[sel].sum())})
        print(json.dumps(rows[-1]))
    C = pd.DataFrame(rows); C.to_csv(os.path.join(OUT, "cost_q2_advance_by_year.csv"), index=False, encoding="utf-8-sig")
    return {k: int(C[k].sum()) for k in ("test_n7", "test_poor7", "test_below6_7", "test_n_cut", "test_poor_cut", "test_below6_cut")}


if __name__ == "__main__":
    if "--advance" in sys.argv:                                      # add part C to an existing summary
        fp = os.path.join(OUT, "cost_summary.json"); summ = json.load(open(fp, encoding="utf-8"))
        summ["q2_advance"] = part_c(); json.dump(summ, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("done"); sys.exit()
    B = part_b()
    A = part_a()
    summ = {"costs_per_inspection": COSTS, "q2": B, "q1": {}}
    for tg in ("y", "y_cross", "y_poor"):
        a = A[A.target == tg]
        summ["q1"][tg] = {nm: {"extra_inspections_by_year": a[f"{nm}_extra_inspections"].round(1).tolist(),
                               "extra_share_by_year": a[f"{nm}_extra_share"].round(4).tolist(),
                               "k_by_year": a.k.tolist(), "model_found_by_year": a.model_found.tolist(),
                               "found_at_k_by_year": a[f"{nm}_found_at_k"].round(1).tolist()} for nm in ("rule_A", "rule_C")}
    summ["q2_advance"] = part_c()
    json.dump(summ, open(os.path.join(OUT, "cost_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done")
