# -*- coding: utf-8 -*-
"""
Run every experiment in the order the report uses it.

  python run_all.py            # main results only (pipeline + checks + decision analysis)
  python run_all.py --climate  # also the climate experiments (needs the climate files from download_data.py)
  python run_all.py --smoke    # quick code check: pipeline on 5% of the data, nothing else

Each step is a separate Python process, so a failure stops the run and names the step.
"""
import os, sys, subprocess, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))

MAIN = [
    ["pipeline.py"],                 # results/main : baselines, XGBoost, MLP, test metrics, random-split check
    ["exp_checks.py"],               # results/main/exp_checks.json : bridge-level random split, cycle strata, reversals
    ["exp_poor.py"],                 # results/main/exp_poor.json   : model trained only on "entering poor"
    ["decision_value.py", "score"],  # results/decision : test-pair scores (3 seeds) + impact fields
    ["decision_value.py", "analyze"],#                    capture by budget, calibration, decision curve
    ["decision_poor.py"],            #                    "entering poor" orders
    ["decision_checks.py"],          #                    inspection gap, threshold-crossing drops, per-state checks
    ["decision_rolling.py"],         #                    four test years vs simple rules A/B/C
    ["decision_whom.py"],            # results/decision/whom : which bridges the model finds that rule C misses
    ["extension.py"],                # results/extension : 48-month rule (Method 1), rating floor 7 vs model, conformal cap
    ["cost.py"],                     # results/cost : extra inspections / extensions in counts, for the dollar figures
    ["checks_extra.py"],             # results/checks : test intervals, grid-edge check, subgroup residuals, demo file
]
CLIMATE = [
    ["climate_prep.py"],             # county codes + distance to coast (cache)
    ["climate_exp.py"],              # results/climate : XGBoost with/without climate (M0-M4) + SHAP
    ["climate_noloc.py"],            # same without state code / coordinates (L0, L1, L3)
    ["climate_noloc_shap.py"],
    ["climate_emonths.py"],          # removes E_MONTHS (months to next inspection) from the climate sets
    ["climate_gru.py"],              # GRU over 5-year histories (G0, G2, G3)
]


def run(step):
    t0 = time.time()
    print(f"\n=== {' '.join(step)}", flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, step[0])] + step[1:], cwd=HERE)
    if r.returncode != 0:
        sys.exit(f"step failed: {' '.join(step)} (exit {r.returncode})")
    print(f"=== {' '.join(step)} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--climate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        run(["pipeline.py", "--smoke"])
    else:
        for s in MAIN + (CLIMATE if a.climate else []):
            run(s)
    print("\nall steps finished")
