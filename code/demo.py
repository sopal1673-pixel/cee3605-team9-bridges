"""Demo: what an agency would receive — a ranked early-inspection list for its bridges.

Runs in seconds with no download (pandas + numpy only). It reads the saved test-pair scores for one state,
Iowa (results_reference/demo/iowa_2024_scores.csv, written by checks_extra.py):

  p_action    model probability that the lowest rating crosses an action threshold at the next inspection
              (good -> fair, fair -> poor, or into the 12-month range); the threshold-crossing model of decision_rolling.py
  rule_c      the same event's rate in rule C's cell (lowest rating x components at that rating x age band)
  p_any_drop  main XGBoost model (any drop of 1+ point)

and prints the top of the list, with what actually happened at the 2025 inspection (never seen by the model),
then compares the model with rule C at Iowa's share of the national budget.

usage:  python demo.py            (top 10)
        python demo.py --n 20
"""
import os, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "results_reference", "demo", "iowa_2024_scores.csv"))


def found(d, col, k, reps=20):
    """events found in the top k of an order; ties broken at random, averaged over reps"""
    rng = np.random.default_rng(0); out = []
    for _ in range(reps):
        o = np.lexsort((rng.random(len(d)), -d[col].values))
        out.append(d.crossed.values[o[:k]].sum())
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    d = pd.read_csv(SRC, dtype={"structure": str})
    d = d.sort_values("p_action", ascending=False).reset_index(drop=True)
    k = int(round(len(d) * 26362 / 313001))            # same share as the national budget k (8.4%)
    pd.set_option("display.width", 160)
    show = d.head(a.n)[["structure", "lowest_rating_2024", "age", "adt", "interval_months", "p_action", "lowest_rating_2025", "crossed"]].copy()
    for c in ("age", "adt", "interval_months"):
        show[c] = show[c].astype("Int64")
    print(f"Iowa: {len(d):,} bridges re-inspected between the 2024 and 2025 records; "
          f"{d.crossed.sum():,} crossed an action threshold ({d.crossed.mean():.1%})\n")
    print(f"Inspect first - top {a.n} of the list (2025 outcome shown for checking only):")
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    m, r = found(d, "p_action", k, reps=1), found(d, "rule_c", k)
    print(f"\nAt Iowa's share of the national budget (top {k:,} bridges = 8.4%):")
    print(f"  model  {m:,.0f} of {d.crossed.sum():,} threshold crossings found")
    print(f"  rule C {r:,.0f}  (ties broken at random, mean of 20)")
    print(f"  random {k * d.crossed.mean():,.0f}")


if __name__ == "__main__":
    main()
