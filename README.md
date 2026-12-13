# Team 9 — Which bridges first, and which can wait?

Predicting drops in the lowest component condition rating of U.S. bridges from the FHWA National Bridge Inventory (NBI).
CEE3605 Artificial Intelligence and Civil & Environmental Engineering, Fall 2026, Yonsei University.

## What the code does

For every bridge that was re-inspected between year Y and year Y+1, we take the lowest of four NBI condition
ratings (deck 058, superstructure 059, substructure 060, culvert 062). The label is 1 when that lowest rating
falls by one point or more at the next inspection.

- Training pairs: 2020→21, 2021→22, 2022→23 (window of 3, chosen on validation)
- Validation pair: 2023→24 (all hyperparameters and early stopping)
- Test pair: 2024→25 (used once)
- Baselines: B1 no model (constant score, ties broken at random) · B2 higher current rating first · B3 logistic regression ·
  simple rules A/B/C (rating, number of components at that rating, age band) in `decision_rolling.py`
- Models: XGBoost (main), MLP in PyTorch, GRU over 5-year histories (climate experiment)
- Metrics: PR-AUC, ROC-AUC, recall@k with k = number of test bridges on a 12-month inspection cycle (26,362)

## Demo — no download needed

```bash
pip install pandas numpy
python code/demo.py          # Iowa's early-inspection list from the saved test-pair scores, in seconds
```

It prints the top of Iowa's list from the threshold-crossing model (probability that the lowest rating crosses
good→fair, fair→poor or into the 12-month range at the next inspection), with the 2025 outcome for checking, and
compares the model with rule C at Iowa's share of the national budget: 818 bridges, 148 vs 95 crossings found (random 36).

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

cd code
python download_data.py --nbi-only   # about 650 MB from fhwa.dot.gov, no login
python run_all.py --smoke            # code check in a few minutes (5% of the data)
python pipeline.py                   # main result, about 50 min on a laptop CPU
```

Checked 2026-12-11 on a fresh folder: download about 3 min, `pipeline.py` about 48 min. Pair statistics, k, every
validation score in `trials.csv`, the chosen settings (285 trees) and all test metrics matched `results_reference/main/`
exactly (largest difference 0.0); the random-split check gave 0.3423 as before.

To reproduce everything in the report:

```bash
python download_data.py              # NBI + NOAA climate + coastline
python run_all.py --climate
```

Set `TEAM9_DATA` / `TEAM9_RESULTS` to keep data or results somewhere other than `data/` and `results/`.

## Expected main result (test pair 2024→25)

| Model | PR-AUC | ROC-AUC | recall@k |
|---|---|---|---|
| B1 no model (= base rate) | 0.094 | 0.500 | 8.4% |
| B2 higher rating first | 0.157 | 0.648 | 21.6% |
| B3 logistic regression | 0.204 | 0.699 | 22.1% |
| MLP | 0.244 | 0.720 | 25.6% |
| **XGBoost** | **0.253** | **0.728** | **26.2%** |

95% intervals of PR-AUC (1,000 resamples of the 53 state-level jurisdictions, `checks_extra.py`): XGBoost 0.223–0.280,
MLP 0.215–0.270, logistic 0.177–0.234, higher rating first 0.133–0.186; XGBoost − MLP +0.009 (0.004–0.013, paired).
Training seeds are not varied inside these intervals.

Chosen XGBoost: `max_depth=8, min_child_weight=20, learning_rate=0.05, scale_pos_weight=1`, number of trees set
by early stopping on validation PR-AUC (285). Every tried setting — 16 XGBoost runs (3 windows, a 3×2×2 grid of
depth × min_child_weight × class weight, one lower-learning-rate rerun; the 3-year window run is the same run as one
grid cell, so 15 distinct settings), 2 for logistic regression, 8 for the MLP —
is in `results_reference/main/trials.csv` (and `results/main/trials.csv` after a re-run) with its validation score. The 12 grid points differ by about 0.004 (0.2651–0.2692) in
validation PR-AUC, so the choice of XGBoost settings is not what drives the result.

## Interval extension (`extension.py`)

```bash
python extension.py                  # about 15 min; needs the NBI files only -> results/extension/
```

Inside the Method 1 pool (24-month bridges that meet the criteria codable in NBI: items 58-62, 61, 66, 53/54, 43/44, 113),
four test years pooled, extending the same number of bridges as a rating floor of 7 (267,550):

| | Rating floor 7 | Model (one per event, same settings) |
|---|---|---|
| Poor entries found one cycle late | 169 | 104 |
| Drops below rating 6 found late | 1,837 | 1,229 |

Within each state (each state extends exactly its own floor-7 number, the model only chooses which bridges): 134 poor entries and
1,680 drops below 6 found late (state-bootstrap intervals of the differences 10-64 and 47-294). Part of the national gain
comes from moving extensions between states, mostly away from California. One list from the below-6 model gives 119 and 1,229. Cutting the
poor-entry model where it misses as many poor entries as the floor (169) extends 311,307 but finds 3,395 drops below 6 late; the 10% conformal
threshold extends 226,720 and finds 66 poor entries and 1,129 drops below 6 late (`other_event` in the json).

Reference output: `results_reference/extension/extension_final.json` (per year, pooled with state-cluster bootstrap
intervals, sensitivity without California / without culverts / narrow Method 1 list, conformal thresholds calibrated inside Method 1, cross-use of the two models, within-state comparison, other event at the two model cuts) and
`extension_frontier.csv`. Routine permit loads, fatigue details and observed scour are not in the NBI files, so the pool
is wider than the legal one.

## Costs (`cost.py`)

```bash
python cost.py                       # about 10 min; needs results/decision and results/extension -> results/cost/
```

Uses the saved scores only. Early order: in each test year, the budget rule C (or rule A) needs, with ties broken at random
(expected value), to find as many events as the model finds at k. In the three test years not used for tuning, rule C needs
29–38% more inspections for drops that change the action (7,521–11,744 a year), 49–58% for entering poor, 20–29% for any drop.
48 months: the below-6 model's list cut where neither late count exceeds the rating floor 7 extends 26,784 more
bridge-inspections over four years (late poor entries 154 vs 169, drops below 6 1,837 vs 1,837), but that cut uses the
test-year outcomes. Placed in advance (score threshold set on the validation pair, applied to the test pair) it extends
307,565 and leaves 185 poor entries and 2,240 drops below 6 late (`cost_q2_advance_by_year.csv`), so the report gives no
dollar figure for the 48-month rule. Dollar figures for the early order multiply the counts by $2,000 (87 FR 27396,
impact analysis) or $800–1,200 (ACEC–INDOT 2010). Reference output: `results_reference/cost/`.

## Checks added after review (`checks_extra.py`)

```bash
python checks_extra.py               # about 10 min; needs the NBI files, results/main/run_info.json and results/decision -> results/checks/
```

Re-trains the chosen models with the settings in `results/main/run_info.json` (test scores identical to Table 2) and adds:
state-cluster bootstrap intervals for the test metrics (`test_metrics_ci.csv`), an edge check of the XGBoost grid on the
validation pair (depth 10 with min_child_weight 20; depth 8/10/12 with 50: 0.2685–0.2697 vs 0.2692 chosen,
`grid_edge_check.csv`), drop rate by current lowest rating for all 11 pairs (`drop_rate_by_rating.csv`), residuals by
subgroup (`subgroup_residuals.csv`) and the demo file (`iowa_2024_scores.csv`). Reference output: `results_reference/checks/`
and `results_reference/demo/`.

## Files

```
code/
  download_data.py      public inputs -> data/
  run_all.py            runs the steps below in order
  pipeline.py           main experiment (time split, baselines, XGBoost, MLP, failure groups, random-split check)
  exp_checks.py         bridge-level random split, inspection-cycle strata, drops that reverse
  exp_poor.py           a separate model for "entering poor" (rating >=5 -> <=4)
  decision_value.py     model ranking used as an inspection order: capture per budget, calibration, decision curve
  decision_poor.py      the same for "entering poor"
  decision_checks.py    checks on the decision analysis
  decision_rolling.py   four test years (2021-2024) vs simple rules A/B/C
  decision_whom.py      which bridges the model finds that rule C misses
  extension.py          48-month interval rule (2022 NBIS Method 1): rating floor 7 vs model ranking, state bootstrap,
                        split-conformal threshold targeting a share of delayed poor entries inside Method 1
  cost.py               extra inspections a simple rule needs to match the model; extra 48-month extensions at the floor's late counts
  checks_extra.py       test intervals, grid-edge check, drop rate by rating, subgroup residuals, demo file
  demo.py               ranked list for one state from saved scores (runs without the data download)
  climate_*.py          county climate (NOAA nClimGrid-Daily) and distance to coast as extra inputs; GRU
results_reference/      the outputs we obtained (csv/json), for checking without re-running
```

Notes

- Comments are in English. Some scripts keep Korean column names and log lines; `results_reference/` was produced by our Korean-label version, so its column names are Korean.
- Reference runs: `main/` 2026-12-04 (`exp_checks.json`, `exp_poor.json` 2026-11-30, data 2018–2025 at that
  time; the pairs they use are the same), `decision/` 2026-12-08, `climate/` 2026-12-07/08.
- Reversing drops: the numbers in the report (4,293 drops re-inspected within a year, 11.6% revert, 6.4% vs 17.2%
  in the top k) come from `main/exp_checks.json` (2026-11-30 run). `main/reversal_check.csv` from `pipeline.py` uses an
  older, broader definition and gives different numbers; it is kept only for completeness.
- Seeds: Table 2 is seed 0 (7,745 drops at k). The decision analysis (`decision/`) averages the scores of seeds 0–2
  (7,740). The four-year rolling comparison uses the same settings and seed 0 but rebuilds the data in its own loop;
  early stopping ended at 405 trees instead of 285 (7,710 drops in 2024→25). All differ by less than 0.6%.
- XGBoost uses fixed seeds (`random_state=0`); MLP/GRU use `torch.manual_seed`. CPU thread scheduling can still
  move the last digit of MLP/GRU scores.
- 2014–2017 NBI files are published one file per state; `download_data.py` joins them into one file
  (byte-identical to the file we used).

## Data sources

- FHWA, National Bridge Inventory, delimited files 2014–2025: https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm
- FHWA, Recording and Coding Guide for the Structure Inventory and Appraisal of the Nation's Bridges (item definitions)
- NOAA nClimGrid-Daily, county averages (EpiNOAA v1.0.0, NOAA Open Data on AWS)
- Natural Earth, 1:10m coastline

- FHWA, memorandum "Inspection Interval Guidance" (HIBS-40, 2022-06-13) and 23 CFR 650.311 for the Method 1 criteria

All are public; no permission is needed.
