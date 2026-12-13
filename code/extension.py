# -*- coding: utf-8 -*-
"""Inspection-interval extension (24 -> 48 months): model ranking vs a rating floor inside the 2022 NBIS Method 1 rule.

Steps (about 15 min on a laptop CPU):
  1. read the NBI items that Method 1 uses (1995 coding guide) for 2020-2024
  2. train two XGBoost models per test year T = 2021..2024 (train pairs T-4..T-2, validate T-1, test T; same settings as
     the main model): 'poor' = lowest rating >= 5 now and <= 4 at the next inspection,
     'elig' = lowest rating >= 6 now and <= 5 at the next inspection (below the Method 1 condition line)
  3. inside the Method 1 pool, compare a rating floor of 7 with the model at the same number of bridges extended,
     with a state-cluster bootstrap, sensitivity checks and a split-conformal threshold targeting a share of delayed poor entries
A 'miss' is an event on a bridge moved to 48 months: it would be found one inspection cycle late.
Output: results/extension/extension_final.json, extension_frontier.csv"""
import os, sys, json, zipfile
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, BASE)
import pipeline as P
OUT = os.path.join(P.RESULTS, "extension"); os.makedirs(OUT, exist_ok=True)
XGB_P = dict(max_depth=8, learning_rate=0.05, min_child_weight=20, scale_pos_weight=1, random_state=0)
TESTS = (2021, 2022, 2023, 2024); NBOOT = 2000
M1_ITEMS = ["STATE_CODE_001", "STRUCTURE_NUMBER_008", "RECORD_TYPE_005A", "APPR_KIND_044A", "APPR_TYPE_044B",
            "VERT_CLR_OVER_MT_053", "VERT_CLR_UND_REF_054A", "VERT_CLR_UND_054B", "INVENTORY_RATING_066",
            "STRUCTURE_KIND_043A", "STRUCTURE_TYPE_043B", "SCOUR_CRITICAL_113", "CHANNEL_COND_061"]


def read_fields():
    for y in range(2020, 2025):
        fp = os.path.join(OUT, f"m1_fields_{y}.pkl")
        if os.path.exists(fp): continue
        z = zipfile.ZipFile(os.path.join(P.DATA, f"{y}.zip")); name = z.namelist()[0]
        df = pd.read_csv(z.open(name), usecols=lambda c: c.strip("'\" ") in M1_ITEMS, dtype=str, encoding="latin1", quotechar="'")
        df.columns = [c.strip("'\" ") for c in df.columns]; df = df.apply(lambda s: s.str.strip())
        df = df[df.RECORD_TYPE_005A == "1"].copy()
        df["key"] = df.STATE_CODE_001 + "|" + df.STRUCTURE_NUMBER_008
        df.drop(columns=["STATE_CODE_001", "STRUCTURE_NUMBER_008", "RECORD_TYPE_005A"]).drop_duplicates("key").to_pickle(fp)


def train_scores():
    if all(os.path.exists(os.path.join(OUT, f"scores_{T}.pkl")) for T in TESTS): return
    years = {yv: P.load_year(yv) for yv in range(2016, 2026)}
    pairs = {}
    for yv in range(2017, 2025):
        m = P.make_pair(yv, years); m["y_elig"] = ((m.low >= 6) & (m.low_n <= 5)).astype("int8"); pairs[yv] = m
    keep = ["key", "low", "low_n", "y_poor", "y_elig", "INSPECT_FREQ_MONTHS_091", "SCOUR_CRITICAL_113", "STRUCTURE_KIND_043A",
            "STRUCTURE_TYPE_043B", "ADT_029", "AGE", "STATE_CODE_001"] + P.COND
    for T in TESTS:
        tr0 = pd.concat([pairs[p] for p in (T - 4, T - 3, T - 2)], ignore_index=True); va0, te0 = pairs[T - 1], pairs[T]
        out = {"val": va0[keep].assign(split="val"), "test": te0[keep].assign(split="test")}
        for tg, lo in (("y_poor", 5), ("y_elig", 6)):                           # each model is trained on bridges that can have the event
            tr, va, te = (d[d.low >= lo].reset_index(drop=True) for d in (tr0, va0, te0))
            enc = P.Encoder().fit(tr)
            m = P.fit_xgb(enc.xgb(tr), tr[tg].values, enc.xgb(va), va[tg].values, XGB_P)
            for sp, d in (("val", va), ("test", te)):
                s = pd.DataFrame({"key": d.key.values, f"p_{tg}": m.predict_proba(enc.xgb(d))[:, 1]})
                out[sp] = out[sp].merge(s, on="key", how="left")
            P.log(f"T={T} {tg} trees {m.best_iteration + 1}")
        pd.concat([out["val"], out["test"]], ignore_index=True).to_pickle(os.path.join(OUT, f"scores_{T}.pkl"))


read_fields(); train_scores()


def m1(d, strict=False):
    """23 CFR 650.311(a)(1)(iii)(A) Method 1, items available in the 1995 coding guide (FHWA memo 2022-06-13, Table 2).
    Not codable from NBI: routine permit loads, fatigue details, observed scour."""
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    cond = d.low >= 6
    chan = d.CHANNEL_COND_061.isin(["6", "7", "8", "9", "N"])
    load = num("INVENTORY_RATING_066") >= 32.4                                  # HS-20 = MS18 = 32.4 t
    clr = (num("VERT_CLR_OVER_MT_053") >= 4.20) & ((d.VERT_CLR_UND_REF_054A != "H") | (num("VERT_CLR_UND_054B") >= 4.20))
    kinds, types, scour = ((["2", "3", "4", "5"], ["01", "02", "05"], ["5", "8"]) if strict else
                           (["1", "2", "3", "4", "5", "6"], ["01", "02", "04", "05", "07", "19"], ["5", "8", "9", "N"]))
    main = d.STRUCTURE_KIND_043A.isin(kinds) & d.STRUCTURE_TYPE_043B.isin(types)
    appr = (d.APPR_KIND_044A.isin(["0"]) & d.APPR_TYPE_044B.isin(["00"])) | (d.APPR_KIND_044A.isin(kinds) & d.APPR_TYPE_044B.isin(types))
    return cond & chan & load & clr & main & appr & d.SCOUR_CRITICAL_113.isin(scour)


def load(T, split):
    yr = T if split == "test" else T - 1
    a = pd.read_pickle(os.path.join(OUT, f"scores_{T}.pkl")); a = a[a.split == split]
    a = a.drop(columns=["SCOUR_CRITICAL_113", "STRUCTURE_KIND_043A", "STRUCTURE_TYPE_043B"])
    f = pd.read_pickle(os.path.join(OUT, f"m1_fields_{yr}.pkl"))
    a = a.merge(f, on="key", how="left")
    return a[(a.INSPECT_FREQ_MONTHS_091 == 24) & (a.low >= 5)].reset_index(drop=True)


def thr(pos_scores, delta):
    """Split-conformal threshold: k-th smallest calibration score of the positives, k = floor(delta (n+1))."""
    s = np.sort(pos_scores); k = int(np.floor(delta * (len(s) + 1)))
    return -np.inf if k < 1 else s[k - 1]


def compare(E, score, event, w=None, o=None):
    """Inside pool E: rating floor 7 vs the model at the same number extended, and the model at the same number missed.
    w = integer weights (state-cluster bootstrap); o = precomputed score order."""
    w = np.ones(len(E)) if w is None else w
    y = E[event].values * w; r7 = (E.low.values >= 7)
    n7 = (w * r7).sum(); miss7 = (y * r7).sum()
    o = np.argsort(E[score].values, kind="stable") if o is None else o
    cn = np.cumsum(w[o]); cm = np.cumsum(y[o])
    i = min(np.searchsorted(cn, n7, side="left"), len(cn) - 1)
    j = np.searchsorted(cm, miss7, side="right") - 1                             # last position with misses <= floor-7 misses
    return dict(n=w.sum(), n7=n7, miss_all=y.sum(), miss7=miss7, miss_model=cm[i], n_same_miss=cn[j] if j >= 0 else 0.0)


res = {"per_year": {}, "pooled": {}, "sens": {}, "conformal_m1": {}, "frontier": None}
pools = {}
for T in TESTS:
    te, va = load(T, "test"), load(T, "val")
    te["m1"] = m1(te); te["m1s"] = m1(te, strict=True); va["m1"] = m1(va)
    pools[T] = (te, va)
    E = te[te.m1].reset_index(drop=True)
    r = {"pool_24m_low5": len(te), "pool_poor": int(te.y_poor.sum())}
    for ev, sc in (("y_poor", "p_y_poor"), ("y_elig", "p_y_elig")):
        r[ev] = {k: float(v) for k, v in compare(E, sc, ev).items()}
    # cross-use: each model's selection (same number as floor 7) scored on the other event
    for sc, ev in (("p_y_poor", "y_elig"), ("p_y_elig", "y_poor")):
        o = np.argsort(E[sc].values, kind="stable")[:int((E.low >= 7).sum())]
        r[f"cross_{sc}_on_{ev}"] = int(E[ev].values[o].sum())
    # split conformal calibrated inside Method 1 (decision-relevant): with the validation-year poor entries of the
    # Method 1 pool as calibration set, at most delta of the Method 1 poor entries fall in the extended set (in expectation)
    r["conformal_in_m1"] = {}
    vm = va[va.m1]
    for dl in (0.01, 0.02, 0.05, 0.10, 0.15, 0.20):
        t = thr(vm.p_y_poor.values[vm.y_poor.values == 1], dl); e = E.p_y_poor.values < t
        r["conformal_in_m1"][str(dl)] = dict(n_calib=int(vm.y_poor.sum()), extended=int(e.sum()), missed=int(E.y_poor.values[e].sum()),
                                             m1_poor=int(E.y_poor.sum()), miss_share=float(E.y_poor.values[e].sum() / E.y_poor.sum()))
    # network-level variant: calibration on all poor entries of the 24-month pool (non-Method-1 entries scored inf)
    r["conformal"] = {}
    for dl in (0.01, 0.02, 0.05):
        sv = np.where(va.m1.values, va.p_y_poor.values, np.inf)[va.y_poor.values == 1]
        t = thr(sv, dl); e = te.m1.values & (te.p_y_poor.values < t)
        r["conformal"][str(dl)] = dict(extended=int(e.sum()), missed=int(te.y_poor.values[e].sum()),
                                       miss_rate=float(te.y_poor.values[e].sum() / te.y_poor.sum()))
    res["per_year"][T] = r

# ---- pooled over the four test years, with a state-cluster bootstrap (resample the 52 jurisdictions with replacement)
def pooled(filt=lambda E: E, col="m1"):
    out = {}
    Es = []
    for T in TESTS:
        E = pools[T][0]; E = filt(E[E[col]]).reset_index(drop=True); Es.append(E)
    states = sorted(set().union(*[set(E.STATE_CODE_001) for E in Es]))
    idx = [E.STATE_CODE_001.map({s: i for i, s in enumerate(states)}).values for E in Es]
    for ev, sc in (("y_poor", "p_y_poor"), ("y_elig", "p_y_elig")):
        od = [np.argsort(E[sc].values, kind="stable") for E in Es]
        pt = [compare(E, sc, ev) for E in Es]
        tot = {k: float(sum(p[k] for p in pt)) for k in pt[0]}
        rng = np.random.default_rng(0); B = []
        for _ in range(NBOOT):
            cnt = np.bincount(rng.integers(0, len(states), len(states)), minlength=len(states)).astype(float)
            bs = [compare(E, sc, ev, cnt[ix], o) for E, ix, o in zip(Es, idx, od)]
            B.append([sum(b["miss7"] - b["miss_model"] for b in bs), sum(b["n_same_miss"] - b["n7"] for b in bs),
                      sum(b["miss_model"] for b in bs) / max(sum(b["miss7"] for b in bs), 1)])
        B = np.array(B)
        tot["diff_miss"] = tot["miss7"] - tot["miss_model"]; tot["diff_miss_ci"] = np.percentile(B[:, 0], [2.5, 97.5]).tolist()
        tot["extra_extended"] = tot["n_same_miss"] - tot["n7"]; tot["extra_extended_ci"] = np.percentile(B[:, 1], [2.5, 97.5]).tolist()
        tot["ratio_miss"] = tot["miss_model"] / tot["miss7"]; tot["ratio_miss_ci"] = np.percentile(B[:, 2], [2.5, 97.5]).tolist()
        tot["p_diff_le0"] = float((B[:, 0] <= 0).mean())
        out[ev] = tot
    return out

res["pooled"] = pooled()
res["sens"]["no_california"] = pooled(lambda E: E[E.STATE_CODE_001 != "06"])
res["sens"]["no_culverts"] = pooled(lambda E: E[E.STRUCTURE_TYPE_043B != "19"])
res["sens"]["strict_m1"] = pooled(col="m1s")

# ---- where the pooled gain comes from: California (state 06) at the national cut
ca = {}
for ev, sc in (("y_poor", "p_y_poor"), ("y_elig", "p_y_elig")):
    f7 = fm = n7c = nmc = 0
    for T in TESTS:
        E = pools[T][0]; E = E[E.m1].reset_index(drop=True); r7 = E.low.values >= 7
        o = np.argsort(E[sc].values, kind="stable")[:int(r7.sum())]; m = np.zeros(len(E), bool); m[o] = True
        c = (E.STATE_CODE_001 == "06").values; f7 += int(E[ev].values[r7 & c].sum()); fm += int(E[ev].values[m & c].sum())
        n7c += int((r7 & c).sum()); nmc += int((m & c).sum())
    ca[ev] = {"floor7_california": f7, "model_california": fm, "floor7_extended_california": n7c, "model_extended_california": nmc}
res["california_share"] = ca

# ---- within-state comparison: each state extends exactly its own floor-7 number and the model only chooses which bridges
ws = {}
for ev, sc, other in (("y_poor", "p_y_poor", "y_elig"), ("y_elig", "p_y_elig", "y_poor")):
    rows = []
    for T in TESTS:
        E = pools[T][0]; E = E[E.m1].reset_index(drop=True)
        for s, g in E.groupby("STATE_CODE_001"):
            r7 = g.low.values >= 7; n7 = int(r7.sum()); o = np.argsort(g[sc].values, kind="stable")[:n7]
            rows.append((T, s, n7, int(g[ev].values[r7].sum()), int(g[ev].values[o].sum()), int(g[other].values[o].sum())))
    R = pd.DataFrame(rows, columns=["T", "state", "n7", "floor7", "model", "model_on_other"])
    st = R.groupby("state")[["floor7", "model"]].sum(); d = (st.floor7 - st.model).values
    rng = np.random.default_rng(0); B = np.array([d[rng.integers(0, len(d), len(d))].sum() for _ in range(NBOOT)])
    noca = R[R.state != "06"]
    ws[ev] = {"extended": int(R.n7.sum()), "floor7": int(R.floor7.sum()), "model": int(R.model.sum()),
              "diff": int(d.sum()), "diff_ci": np.percentile(B, [2.5, 97.5]).tolist(), "p_diff_le0": float((B <= 0).mean()),
              "states_better": int((d > 0).sum()), "states_worse": int((d < 0).sum()),
              "by_year": R.groupby("T")[["floor7", "model"]].sum().astype(int).values.tolist(),
              "no_california": [int(noca.floor7.sum()), int(noca.model.sum())],
              f"model_on_{other}": int(R.model_on_other.sum())}
res["within_state"] = ws

# ---- the other event at the two model cuts of Table 3: the poor-entry model cut where it misses as many poor entries as
# floor 7, and the 10% conformal threshold; both scored on poor entries and on drops below 6
oe = {k: {"extended": 0, "y_poor": 0, "y_elig": 0} for k in ("floor7", "same_poor_cut", "conformal_0.1")}
for T in TESTS:
    te, va = pools[T]; E = te[te.m1].reset_index(drop=True)
    o = np.argsort(E.p_y_poor.values, kind="stable"); cm = np.cumsum(E.y_poor.values[o])
    j = np.searchsorted(cm, E.y_poor.values[E.low.values >= 7].sum(), side="right") - 1
    vm = va[va.m1]; t = thr(vm.p_y_poor.values[vm.y_poor.values == 1], 0.10)
    for k, sel in (("floor7", np.flatnonzero(E.low.values >= 7)), ("same_poor_cut", o[:j + 1]),
                   ("conformal_0.1", np.flatnonzero(E.p_y_poor.values < t))):
        oe[k]["extended"] += len(sel)
        for ev in ("y_poor", "y_elig"):
            oe[k][ev] += int(E[ev].values[sel].sum())
res["other_event"] = oe

# ---- frontier (pooled 4 years): bridges extended vs poor entries missed, model order inside Method 1
rows = []
for T in TESTS:
    E = pools[T][0]; E = E[E.m1]
    o = np.argsort(E.p_y_poor.values, kind="stable")
    rows.append(pd.DataFrame({"T": T, "share": (np.arange(len(E)) + 1) / len(E), "n": np.arange(len(E)) + 1,
                              "miss_poor": np.cumsum(E.y_poor.values[o])}))
F = pd.concat(rows); grid = np.round(np.arange(0.02, 1.0001, 0.02), 2); fr = []
for g in grid:
    s = [d[d.share <= g + 1e-12].iloc[-1] for _, d in F.groupby("T")]
    fr.append({"share_of_M1": g, "extended": int(sum(x.n for x in s)), "missed_poor": int(sum(x.miss_poor for x in s))})
pd.DataFrame(fr).to_csv(os.path.join(OUT, "extension_frontier.csv"), index=False)

json.dump(res, open(os.path.join(OUT, "extension_final.json"), "w"), indent=1)
for T in TESTS:
    r = res["per_year"][T]; print(T, {k: {kk: round(vv) for kk, vv in r[k].items()} for k in ("y_poor", "y_elig")}, r["conformal"]["0.01"])
print("within_state", res["within_state"])
print("other_event", res["other_event"])
for nm, d in [("pooled", res["pooled"])] + list(res["sens"].items()):
    for ev in d:
        t = d[ev]; print(nm, ev, {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in t.items()})
