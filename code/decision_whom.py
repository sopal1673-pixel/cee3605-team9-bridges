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
KIND = {"1": "콘크리트", "2": "콘크리트", "3": "강", "4": "강", "5": "PSC", "6": "PSC", "7": "목재"}          # 43A material (simple/continuous merged)
TYPE = {"01": "슬래브", "02": "거더·보", "03": "거더·보", "04": "거더·보", "22": "거더·보", "05": "박스", "06": "박스",
        "21": "박스", "07": "라멘", "09": "트러스", "10": "트러스", "11": "아치", "12": "아치", "19": "암거"}       # 43B design type
OWNER = {"01": "주 도로청", "02": "카운티", "03": "타운", "04": "시"}
COMP = {"DECK_COND_058": "바닥판", "SUPERSTRUCTURE_COND_059": "상부", "SUBSTRUCTURE_COND_060": "하부", "CULVERT_COND_062": "암거"}


def mmyy_to_month(s):
    """NBI inspection date MMYY (leading zero dropped) → month serial number"""
    s = s.astype(str).str.zfill(4); mm = pd.to_numeric(s.str[:-2], errors="coerce"); yy = pd.to_numeric(s.str[-2:], errors="coerce")
    return (2000 + yy) * 12 + mm


def cut(x, edges, labels):
    return pd.cut(x, edges, labels=labels, right=False).astype(object).where(x.notna(), "결측")


def attrs(m):
    """Attributes of test-pair bridges (from the year-T record · only the inspection interval uses the next inspection date)"""
    comp = m[P.COND].apply(pd.to_numeric, errors="coerce")
    a = pd.DataFrame({"key": m.key.values})
    a["등급"] = m.low.astype(int).astype(str).values
    a["부재수"] = comp.eq(m.low, axis=0).sum(axis=1).clip(lower=1).astype(str).values
    eq = comp.eq(m.low, axis=0)
    a["최저부재"] = np.where(eq.sum(axis=1) > 1, "복수", eq.idxmax(axis=1).map(COMP)).astype(object)
    srt = np.sort(comp.values, axis=1)                                   # NaN goes last
    second = np.where(np.isnan(srt[:, 1]), np.nan, srt[:, 1])
    gap = second - m.low.values
    a["차상위차"] = pd.Series(gap).map(lambda g: "부재 1개" if np.isnan(g) else ("0" if g == 0 else ("1" if g == 1 else "2+"))).values
    a["연령"] = cut(m.AGE.reset_index(drop=True).clip(0, 150), [0, 20, 40, 60, 80, 151], ["0-19", "20-39", "40-59", "60-79", "80+"]).values
    a["재료"] = m.STRUCTURE_KIND_043A.map(KIND).fillna("기타").values
    a["형식"] = m.STRUCTURE_TYPE_043B.map(TYPE).fillna("기타").values
    a["주"] = m.STATE_CODE_001.map(FIPS).fillna(m.STATE_CODE_001).values
    a["소유"] = m.OWNER_022.map(OWNER).fillna("기타").values
    a["교통량"] = cut(m.ADT_029.reset_index(drop=True), [0, 100, 1000, 10000, 50000, 1e9], ["<100", "100-999", "1천-1만", "1만-5만", "5만+"]).values
    f = m.INSPECT_FREQ_MONTHS_091.reset_index(drop=True)
    a["점검주기"] = np.select([f <= 12, f <= 24, f.notna()], ["12개월 이하", "13-24개월", "25개월 이상"], "결측")
    iv = (mmyy_to_month(m.DATE_OF_INSPECT_090_n) - mmyy_to_month(m.DATE_OF_INSPECT_090)).reset_index(drop=True)
    a["점검간격"] = np.select([iv <= 13, iv <= 30, iv.notna()], ["13개월 이하", "14-30개월", "31개월 이상"], "결측")
    pc = m.PREV_CHANGE.reset_index(drop=True)
    a["직전변화"] = np.select([pc < 0, pc == 0, pc > 0], ["직전 하락", "그대로", "직전 상승"], "직전 기록 없음")
    a["AGE"] = m.AGE.values; a["ADT"] = m.ADT_029.values; a["간격_월"] = iv.values; a["길이_m"] = m.STRUCTURE_LEN_MT_049.values
    a["low_num"] = m.low.values
    return a


ATTR = ["등급", "부재수", "최저부재", "차상위차", "연령", "재료", "형식", "주", "소유", "교통량", "점검주기", "점검간격", "직전변화"]
NUM = ["AGE", "ADT", "간격_월", "길이_m", "low_num"]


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
    return out.fillna(0).values, cell.fillna("없음").values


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
P.log("읽은 연도", sorted(years))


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
    assert len(sc) == len(te) and set(sc.key) == set(te.key), f"{T}: 점수 파일과 다시 만든 시험 쌍이 다르다"
    te = te.merge(sc[["key", "p_y", "p_y_cross", "rule3_y_cross"]], on="key", how="left")
    A = attrs(te)
    n = len(te); K = {"k12": int((te.INSPECT_FREQ_MONTHS_091 <= 12).sum()), "k5": int(n * .05)}
    for tg in ("y", "y_cross"):
        rule, cell = cell_rule(va, te, tg, KEYS)
        if tg == "y_cross":                                               # cross-check: same as the saved rule C score?
            checks[f"{T}_rule3_y_cross_최대차"] = float(np.nanmax(np.abs(rule - te.rule3_y_cross.values)))
        yt = te[tg].values.astype(float); pm = te[f"p_{tg}"].values
        for bn, k in K.items():
            wm, wr = select_w(pm, k), select_w(rule, k)
            g = {"둘다": yt * wm * wr, "모델만": yt * wm * (1 - wr), "규칙만": yt * (1 - wm) * wr, "둘다놓침": yt * (1 - wm) * (1 - wr)}
            c = {"시험쌍": T, "표적": tg, "예산": bn, "n": n, "발생": int(yt.sum()), "k": k,
                 "모델_잡음": float((yt * wm).sum()), "규칙C_잡음": float((yt * wr).sum()), **{k_: float(v.sum()) for k_, v in g.items()},
                 "선택_겹침": float((wm * wr).sum()), "모델만_선택": float((wm * (1 - wr)).sum()), "규칙만_선택": float((wr * (1 - wm)).sum())}
            c["모델만_선택_적중률"] = c["모델만"] / c["모델만_선택"]; c["규칙만_선택_적중률"] = c["규칙만"] / c["규칙만_선택"]
            c["겹침_적중률"] = c["둘다"] / c["선택_겹침"]; c["순이득"] = c["모델만"] - c["규칙만"]; c["모델/규칙C"] = c["모델_잡음"] / c["규칙C_잡음"]
            counts.append(c)
            # 3-1) by attribute: events · count per group · number selected · precision · recall
            D = A.assign(y=yt, wm=wm, wr=wr, **g)
            for at in ATTR:
                s = D.groupby(at).agg(교량=("y", "size"), 발생=("y", "sum"), 모델_선택=("wm", "sum"), 규칙_선택=("wr", "sum"),
                                      둘다=("둘다", "sum"), 모델만=("모델만", "sum"), 규칙만=("규칙만", "sum"), 둘다놓침=("둘다놓침", "sum")).reset_index()
                s = s.rename(columns={at: "범주"}); s.insert(0, "속성", at)
                s["모델_잡음"] = s.둘다 + s.모델만; s["규칙_잡음"] = s.둘다 + s.규칙만; s["순이득"] = s.모델만 - s.규칙만
                s["순이득_비중"] = s.순이득 / c["순이득"]
                s["모델_재현율"] = s.모델_잡음 / s.발생; s["규칙_재현율"] = s.규칙_잡음 / s.발생
                s["발생률"] = s.발생 / s.교량
                s["모델_적중률"] = s.모델_잡음 / s.모델_선택.replace(0, np.nan); s["규칙_적중률"] = s.규칙_잡음 / s.규칙_선택.replace(0, np.nan)
                s["모델만_무리_비율"] = s.모델만 / c["모델만"]; s["규칙만_무리_비율"] = s.규칙만 / c["규칙만"]; s["전체사건_비율"] = s.발생 / c["발생"]
                s.insert(0, "예산", bn); s.insert(0, "표적", tg); s.insert(0, "시험쌍", T); prof.append(s)
            # 3-1b) rating × type cross-table (which rating/type the bridges picked by the model outside the rule belong to)
            x = D.groupby(["등급", "형식"]).agg(교량=("y", "size"), 발생=("y", "sum"), 모델_선택=("wm", "sum"), 규칙_선택=("wr", "sum"),
                                               모델만=("모델만", "sum"), 규칙만=("규칙만", "sum"), 둘다=("둘다", "sum")).reset_index()
            x = x[(x.모델_선택 > 0) | (x.규칙_선택 > 0)]
            x.insert(0, "예산", bn); x.insert(0, "표적", tg); x.insert(0, "시험쌍", T); cross.append(x)
            # 3-2) weighted median of numeric attributes
            for gn, w in list(g.items()) + [("전체사건", yt)]:
                nums.append({"시험쌍": T, "표적": tg, "예산": bn, "무리": gn, "건수": float(w.sum()), **{f"중앙값_{v}": wmedian(D[v], w) for v in NUM}})
            # 3-3) breakdown by rule C cell: cells fully selected by the rule · cutoff cells · cells not selected
            grp = np.select([wr >= 1 - 1e-12, wr > 0], ["규칙이 다 고른 칸", "경계 칸(일부만)"], "규칙이 안 고른 칸")
            E = pd.DataFrame({"칸무리": grp, "y": yt, "wm": wm, "wr": wr, "my": yt * wm, "ry": yt * wr, "cell": cell})
            e = E.groupby("칸무리").agg(칸수=("cell", "nunique"), 교량=("y", "size"), 발생=("y", "sum"), 규칙_선택=("wr", "sum"), 규칙_잡음=("ry", "sum"),
                                     모델_선택=("wm", "sum"), 모델_잡음=("my", "sum")).reset_index()
            e["규칙_적중률"] = e.규칙_잡음 / e.규칙_선택.replace(0, np.nan); e["모델_적중률"] = e.모델_잡음 / e.모델_선택.replace(0, np.nan)
            e["모델-규칙_잡음"] = e.모델_잡음 - e.규칙_잡음
            e.insert(0, "예산", bn); e.insert(0, "표적", tg); e.insert(0, "시험쌍", T); cells.append(e)
            P.log(f"{T} {tg} {bn}: k {k:,} · 모델 {c['모델_잡음']:.0f} · 규칙C {c['규칙C_잡음']:.1f} · 모델만 {c['모델만']:.0f} · 규칙만 {c['규칙만']:.1f} · 둘다 {c['둘다']:.0f}")
    del va, te, A

C = pd.DataFrame(counts); PR = pd.concat(prof, ignore_index=True); NU = pd.DataFrame(nums); CE = pd.concat(cells, ignore_index=True)

# ---------------------------------------------------------------- 4) cross-check against decision_rolling.py results (k12)
rs = pd.read_csv(os.path.join(SRC, "rolling_summary.csv"))
chk = C[C.예산 == "k12"].merge(rs[["시험쌍", "표적", "k", "모델_잡음", "등급+부재수+연령_잡음"]], on=["시험쌍", "표적"], suffixes=("", "_rolling"))
for _, r in chk.iterrows():
    checks[f"{r.시험쌍}_{r.표적}_k같음"] = bool(r.k == r.k_rolling)
    checks[f"{r.시험쌍}_{r.표적}_모델잡음_차"] = float(r.모델_잡음 - r.모델_잡음_rolling)
    checks[f"{r.시험쌍}_{r.표적}_규칙C잡음_차(rolling은 무작위 10회 평균)"] = float(r.규칙C_잡음 - r["등급+부재수+연령_잡음"])

# ---------------------------------------------------------------- 5) consistency over four years: in how many years the sign of net gain / recall difference agrees per category
PR["재현율_차"] = PR.모델_재현율 - PR.규칙_재현율
piv = PR.pivot_table(index=["표적", "예산", "속성", "범주"], columns="시험쌍", values=["순이득", "순이득_비중", "재현율_차", "발생"], aggfunc="first")
piv.columns = [f"{a}_{b}" for a, b in piv.columns]; piv = piv.reset_index()
ni = [f"순이득_{t}" for t in TESTS]; rd = [f"재현율_차_{t}" for t in TESTS]; sh = [f"순이득_비중_{t}" for t in TESTS]
piv["순이득_양수_해"] = (piv[ni] > 0).sum(axis=1); piv["순이득_음수_해"] = (piv[ni] < 0).sum(axis=1)
piv["재현율차_양수_해"] = (piv[rd] > 0).sum(axis=1)
piv["순이득_평균"] = piv[ni].mean(axis=1); piv["순이득_비중_평균"] = piv[sh].mean(axis=1); piv["재현율_차_평균"] = piv[rd].mean(axis=1)
piv["순이득_비중_최소"] = piv[sh].min(axis=1); piv["순이득_비중_최대"] = piv[sh].max(axis=1)

# ---------------------------------------------------------------- 6) precision within category: is model precision higher in categories where both sides select 100 or more?
PC = PR[(PR.속성 != "주") & (PR.모델_선택 >= 100) & (PR.규칙_선택 >= 100)].copy()
PC["모델이_더_정확"] = PC.모델_적중률 > PC.규칙_적중률
pcs = PC.groupby(["표적", "예산", "시험쌍"]).agg(비교_범주=("모델이_더_정확", "size"), 모델이_더_정확=("모델이_더_정확", "sum")).reset_index()
PC[["시험쌍", "표적", "예산", "속성", "범주", "모델_선택", "규칙_선택", "모델_적중률", "규칙_적중률", "모델이_더_정확"]].to_csv(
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
P.log("끝")
