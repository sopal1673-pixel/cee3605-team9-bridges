# -*- coding: utf-8 -*-
"""Extra cross-checks for the decision analysis (2026-12-08, from an independent review): inspection interval · drops crossing an action threshold · 24-month bridges only · per-state allocation · drop rate by rating"""
import os, sys, json
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
OUT = os.path.join(P.RESULTS, "decision")
t = pd.read_pickle(os.path.join(OUT, "test_scored.pkl")).reset_index(drop=True)
n = len(t); y = t.y.values.astype(float); k = int((t.INSPECT_FREQ_MONTHS_091 <= 12).sum())
rng = np.random.default_rng(0); R = {"n": n, "k": k}
print(t[["DATE_OF_INSPECT_090", "DATE_OF_INSPECT_090_n", "low", "low_n"]].head(3))

def ym(s):
    s = pd.to_numeric(s, errors="coerce"); return (s % 100 + 2000) * 12 + s // 100      # MMYY
gap = (ym(t.DATE_OF_INSPECT_090_n) - ym(t.DATE_OF_INSPECT_090)).values
R["gap_months"] = {"11-13": float(((gap >= 11) & (gap <= 13)).mean()), "23-25": float(((gap >= 23) & (gap <= 25)).mean()),
              "47-49": float(((gap >= 47) & (gap <= 49)).mean()), "median": float(np.nanmedian(gap))}
R["by_gap_drop_rate"] = {str(g): float(y[(gap >= g - 1) & (gap <= g + 1)].mean()) for g in (12, 24, 48)}
R["by_rating_drop_rate"] = {int(a): float(b) for a, b in t.groupby("low").y.mean().items()}

lo, ln = t.low.values, t.low_n.values
cross = (y == 1) & (((lo >= 7) & (ln <= 6)) | ((lo >= 5) & (ln <= 4)) | ((lo >= 4) & (ln <= 3)))
R["crossing_drop_all"] = int(cross.sum()); R["drop_all"] = int(y.sum())

def top(s, kk=k, reps=20, mask=None):
    out = []
    for _ in range(reps):
        o = np.lexsort((rng.random(n), -s))
        if mask is not None: o = o[mask[o]]
        out.append(o[:kk])
    return out
def cnt(tops, v): return float(np.mean([v[o].sum() for o in tops]))
for name, s in {"model": t.score.values, "higher rating first": lo.astype(float), "random": rng.random(n)}.items():
    tp = top(s, reps=1 if name == "model" else 20)
    R[f"k12_{name}"] = {"drop": cnt(tp, y), "crossing_drop": cnt(tp, cross.astype(float)),
                         "after_drop_7plus": cnt(tp, ((y == 1) & (ln >= 7)).astype(float))}
m24 = (gap >= 23) & (gap <= 25); k24 = int(k * m24.mean())
R["24-month only"] = {"n": int(m24.sum()), "k": k24, "model": cnt(top(t.score.values, k24, 1, m24), y), "higher rating first": cnt(top(lo.astype(float), k24, 20, m24), y)}
# allocate the same share (k/n) to every state
res = {"model": 0.0, "higher rating first": 0.0}
for st, g in t.groupby("STATE_CODE_001"):
    kk = int(round(len(g) * k / n)); yy = g.y.values
    res["model"] += yy[np.argsort(-g.score.values)[:kk]].sum()
    res["higher rating first"] += np.mean([yy[np.lexsort((rng.random(len(g)), -g.low.values))[:kk]].sum() for _ in range(20)])
R["by_state_allocation"] = res
k1 = int(n * .01); R["top1%_precision"] = float(y[np.argsort(-t.score.values)[:k1]].mean())
det = t.DETOUR_KILOS_019.values; R["detour_199"] = float((det == 199).mean()); R["detour_199_over"] = float((det > 199).mean())
json.dump(R, open(os.path.join(OUT, "checks.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
