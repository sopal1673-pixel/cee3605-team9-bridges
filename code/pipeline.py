# -*- coding: utf-8 -*-
"""
Team 9 - Predicting drops in the lowest component condition rating of U.S. bridges (FHWA NBI)

Steps
  1) Yearly NBI files (zip) -> read only the needed columns -> cache (pickle)
  2) Year pairs (Y -> Y+1): link by state code + structure number, keep only re-inspected pairs
     (inspection date changed). Label = 1 if the lowest of items 058/059/060/062 drops at the next inspection
  3) Time split: train = the W pairs before 2023->2024 | validation = 2023->2024 | test = 2024->2025
  4) Baselines B1 (predict "no drop" for all), B2 (higher current rating first), B3 (logistic regression)
     + XGBoost + MLP (PyTorch)
  5) Every hyperparameter is chosen on validation PR-AUC; all tried settings are saved to trials.csv
  6) Test (used once): PR-AUC, ROC-AUC, recall@k (k = number of test bridges on a <=12-month cycle),
     k = 1-30% curve, F1 at the validation-fixed threshold, and "entering poor" drops separately

Usage
  python pipeline.py            # full run (about 30-60 min on a laptop CPU)
  python pipeline.py --fast     # 30% of training data, quick check
  python pipeline.py --smoke    # 5% data, one grid point, writes to results/main_smoke/
"""
import os, sys, json, time, zipfile, hashlib, argparse
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__))
# Data folder: <repo>/data by default; set TEAM9_DATA to use another location.
DATA_ROOT = os.path.normpath(os.environ.get("TEAM9_DATA", os.path.join(BASE, "..", "data")))
RESULTS = os.path.normpath(os.environ.get("TEAM9_RESULTS", os.path.join(BASE, "..", "results")))
DATA = os.path.join(DATA_ROOT, "nbi")
CACHE = os.path.join(DATA_ROOT, "cache")
OUT = os.path.join(RESULTS, "main")
SEED = 0

COND = ["DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060", "CULVERT_COND_062"]
NUM_RAW = ["YEAR_BUILT_027", "YEAR_RECONSTRUCTED_106", "ADT_029", "PERCENT_ADT_TRUCK_109",
           "INSPECT_FREQ_MONTHS_091", "MAX_SPAN_LEN_MT_048", "STRUCTURE_LEN_MT_049",
           "DECK_WIDTH_MT_052", "ROADWAY_WIDTH_MT_051", "TRAFFIC_LANES_ON_028A",
           "DEGREES_SKEW_034", "MAIN_UNIT_SPANS_045", "OPERATING_RATING_064",
           "CHANNEL_COND_061", "LAT_016", "LONG_017"]
CAT = ["STATE_CODE_001", "STRUCTURE_KIND_043A", "STRUCTURE_TYPE_043B", "OWNER_022",
       "FUNCTIONAL_CLASS_026", "DECK_STRUCTURE_TYPE_107", "SURFACE_TYPE_108A",
       "DECK_PROTECTION_108C", "SCOUR_CRITICAL_113", "DESIGN_LOAD_031"]
KEEP = ["STRUCTURE_NUMBER_008", "RECORD_TYPE_005A", "DATE_OF_INSPECT_090"] + COND + NUM_RAW + CAT

# Model inputs (built only from the year-Y record and the Y-1 record - no future information)
NUMF = ["CUR_LOWEST"] + COND + ["AGE", "YEARS_SINCE_RECON", "INSPECT_FREQ_MONTHS_091",
        "ADT_029", "PERCENT_ADT_TRUCK_109", "MAX_SPAN_LEN_MT_048", "STRUCTURE_LEN_MT_049",
        "DECK_WIDTH_MT_052", "ROADWAY_WIDTH_MT_051", "TRAFFIC_LANES_ON_028A",
        "DEGREES_SKEW_034", "MAIN_UNIT_SPANS_045", "OPERATING_RATING_064",
        "CHANNEL_COND_061", "LAT", "LON", "PREV_LOWEST", "PREV_CHANGE", "PREV_REINSPECTED"]
LOG1P = ["ADT_029", "MAX_SPAN_LEN_MT_048", "STRUCTURE_LEN_MT_049", "DECK_WIDTH_MT_052",
         "ROADWAY_WIDTH_MT_051", "MAIN_UNIT_SPANS_045"]

VAL_PAIR, TEST_PAIR = 2023, 2024           # a pair is named by its first year
WINDOWS = [3, 5, 8]                        # candidate training windows (W pairs right before validation)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- 1) read + cache
def dms(s):
    """NBI coordinates: latitude DDMMSSss (8 digits), longitude DDDMMSSss (9 digits) -> decimal degrees"""
    v = pd.to_numeric(s, errors="coerce")
    d = np.floor(v / 1e6); m = np.floor(v / 1e4) % 100; sec = (v % 1e4) / 100
    out = d + m / 60 + sec / 3600
    return out.where((d > 0) & (m < 60) & (sec < 60))


def load_year(y):
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, f"{y}.pkl")
    zp = os.path.join(DATA, f"{y}.zip")
    if os.path.exists(cp) and os.path.getmtime(cp) > os.path.getmtime(zp):
        return pd.read_pickle(cp)
    z = zipfile.ZipFile(zp); name = z.namelist()[0]
    head = z.open(name).readline().decode("latin1").strip().split(",")
    head = [h.strip("'\" ") for h in head]
    missing = [c for c in KEEP + ["STATE_CODE_001"] if c not in head]
    if missing:
        log(f"  {y}: missing columns {missing}")
    df = pd.read_csv(z.open(name), usecols=lambda c: c.strip("'\" ") in KEEP, dtype=str,
                     encoding="latin1", quotechar="'")
    df.columns = [c.strip("'\" ") for c in df.columns]
    df = df.apply(lambda s: s.str.strip())
    df = df[df.RECORD_TYPE_005A == "1"].copy()
    df["key"] = df.STATE_CODE_001 + "|" + df.STRUCTURE_NUMBER_008
    for c in COND + [c for c in NUM_RAW if c not in ("LAT_016", "LONG_017")]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    df["LAT"] = dms(df.get("LAT_016")).astype("float32")
    df["LON"] = dms(df.get("LONG_017")).astype("float32")
    df["low"] = df[COND].min(axis=1)
    df = df.drop(columns=["LAT_016", "LONG_017", "RECORD_TYPE_005A", "STRUCTURE_NUMBER_008"],
                 errors="ignore").drop_duplicates("key")
    df.to_pickle(cp)
    log(f"  {y}: cached {len(df):,} bridges")
    return df


# ---------------------------------------------------------------- 2) year pairs
def make_pair(y, years):
    a, b = years[y], years[y + 1]
    m = a.merge(b[["key", "low", "DATE_OF_INSPECT_090"]], on="key", suffixes=("", "_n"))
    m = m[m.low.notna() & m.low_n.notna() & (m.DATE_OF_INSPECT_090 != m.DATE_OF_INSPECT_090_n)].copy()
    if (y - 1) in years:
        p = years[y - 1][["key", "low", "DATE_OF_INSPECT_090"]].rename(
            columns={"low": "PREV_LOWEST", "DATE_OF_INSPECT_090": "PREV_DATE"})
        m = m.merge(p, on="key", how="left")
        m["PREV_CHANGE"] = m.low - m.PREV_LOWEST
        m["PREV_REINSPECTED"] = np.where(m.PREV_DATE.isna(), np.nan,
                                         (m.PREV_DATE != m.DATE_OF_INSPECT_090).astype(float))
    else:
        m["PREV_LOWEST"] = np.nan; m["PREV_CHANGE"] = np.nan; m["PREV_REINSPECTED"] = np.nan
    built = m.YEAR_BUILT_027.where(m.YEAR_BUILT_027 > 1800)
    recon = m.YEAR_RECONSTRUCTED_106.where(m.YEAR_RECONSTRUCTED_106 > 1800)
    m["AGE"] = y - built
    m["YEARS_SINCE_RECON"] = y - recon.fillna(built)
    m["CUR_LOWEST"] = m.low
    m["y"] = (m.low_n < m.low).astype("int8")
    m["y_poor"] = ((m.low >= 5) & (m.low_n <= 4)).astype("int8")
    m["pair"] = y
    return m


# ---------------------------------------------------------------- 3) input matrices
class Encoder:
    """For XGBoost (categoricals as-is) and for logistic/MLP (median fill + missing flags + log + standardize + one-hot)"""

    def fit(self, tr):
        self.cats = {c: pd.Index(tr[c].dropna().unique()) for c in CAT}
        vc = {c: tr[c].value_counts(normalize=True) for c in CAT}
        self.oh = {c: list(vc[c][vc[c] >= 0.005].index) for c in CAT}   # categories under 0.5% -> 'other'
        X = self._num(tr)
        self.med = X.median()
        self.nan_cols = [c for c in NUMF if tr[c].isna().any()]
        Xf = self._fill(X)
        self.mu, self.sd = Xf.mean(), Xf.std().replace(0, 1)
        return self

    def _num(self, d):
        X = d[NUMF].astype("float32").copy()
        for c in LOG1P:
            X[c] = np.log1p(X[c].clip(lower=0))
        return X

    def _fill(self, X):
        miss = X[self.nan_cols].isna().astype("float32").add_suffix("_missing")
        return pd.concat([X.fillna(self.med), miss], axis=1)

    def xgb(self, d):
        X = d[NUMF].astype("float32").copy()
        for c in CAT:
            X[c] = pd.Categorical(d[c], categories=self.cats[c])
        return X

    def dense(self, d):
        Xf = self._fill(self._num(d))
        Xf = (Xf - self.mu) / self.sd
        parts = [Xf.astype("float32")]
        for c in CAT:
            v = d[c].where(d[c].isin(self.oh[c]), "other")
            parts.append(pd.get_dummies(pd.Categorical(v, categories=self.oh[c] + ["other"]),
                                        prefix=c, dtype="float32").set_index(d.index))
        X = pd.concat(parts, axis=1)
        self.dense_cols = list(X.columns)
        return X.values.astype("float32")


# ---------------------------------------------------------------- 4) evaluation
def recall_at_k(y, s, k, reps=1, seed=SEED):
    rng = np.random.default_rng(seed); out = []
    for _ in range(reps):
        order = np.lexsort((rng.random(len(s)), -s))
        out.append(y[order[:k]].sum() / max(y.sum(), 1))
    return float(np.mean(out))


def metrics(y, s, k):
    from sklearn.metrics import average_precision_score, roc_auc_score
    ties = pd.Series(s).nunique() < len(s) / 10
    return {"PR_AUC": float(average_precision_score(y, s)),
            "ROC_AUC": float(roc_auc_score(y, s)) if pd.Series(s).nunique() > 1 else 0.5,
            "recall@k": recall_at_k(y, s, k, reps=20 if ties else 1),
            "base_rate": float(y.mean())}


def best_f1_threshold(y, s):
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.nanargmax(f[:-1]))
    return float(t[i]), float(f[i])


def f1_at(y, s, thr):
    from sklearn.metrics import f1_score
    return float(f1_score(y, (s >= thr).astype(int)))


# ---------------------------------------------------------------- 5) models
def fit_xgb(Xtr, ytr, Xva, yva, params, log_every=0):
    import xgboost as xgb
    p = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
             enable_categorical=True, max_cat_to_onehot=1, subsample=0.8,
             colsample_bytree=0.8, reg_lambda=1.0, n_estimators=2000,
             early_stopping_rounds=50, random_state=SEED, n_jobs=os.cpu_count())
    p.update(params)
    m = xgb.XGBClassifier(**p)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=log_every)
    return m


def fit_mlp(Xtr, ytr, Xva, yva, hidden, dropout, lr, max_epochs=30, patience=3, batch=4096):
    import torch, torch.nn as nn
    from sklearn.metrics import average_precision_score
    torch.manual_seed(SEED); torch.set_num_threads(os.cpu_count())
    layers, d = [], Xtr.shape[1]
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout else [])
        d = h
    layers += [nn.Linear(d, 1)]                       # one output; the sigmoid is inside the loss
    net = nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()                    # binary cross-entropy
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype("float32"))
    Xv = torch.from_numpy(Xva)
    best, best_state, bad, hist = -1, None, 0, []
    g = torch.Generator().manual_seed(SEED)
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = lossf(net(Xt[idx]).squeeze(1), yt[idx])
            loss.backward(); opt.step()              # backpropagation -> weight update
        sv = predict_mlp(net, Xv)
        ap = average_precision_score(yva, sv); hist.append(ap)
        if ap > best + 1e-4:
            best, bad = ap, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net, hist


def predict_mlp(net, X, batch=65536):
    import torch
    net.eval(); out = []
    with torch.no_grad():
        Xt = torch.from_numpy(X) if isinstance(X, np.ndarray) else X
        for i in range(0, len(Xt), batch):
            out.append(torch.sigmoid(net(Xt[i:i + batch]).squeeze(1)).numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- run
def file_info(paths):
    info = {}
    for p in paths:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        info[os.path.basename(p)] = {"bytes": os.path.getsize(p),
                                     "mtime": time.strftime("%Y-%m-%d %H:%M:%S",
                                                            time.localtime(os.path.getmtime(p))),
                                     "sha256": h.hexdigest()[:16]}
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="code check (5%% data, one grid point, output in results/main_smoke/)")
    args = ap.parse_args()
    global OUT
    if args.smoke:
        OUT = OUT + "_smoke"
    os.makedirs(OUT, exist_ok=True)
    trials_path = os.path.join(OUT, "trials.csv")
    trials = []

    def note(row):
        trials.append(row)
        pd.DataFrame(trials).to_csv(trials_path, index=False, encoding="utf-8-sig")

    yrs = sorted(int(f[:4]) for f in os.listdir(DATA) if f.endswith(".zip") and f[:4].isdigit())
    log("year files", yrs)
    years = {y: load_year(y) for y in yrs}
    pairs = {y: make_pair(y, years) for y in yrs if (y + 1) in years}
    for y, p in pairs.items():
        log(f"  pair {y}->{y+1}: re-inspected {len(p):,} | drop {p.y.mean():.2%} | entering poor {p.y_poor.sum():,}")
    va, te = pairs[VAL_PAIR], pairs[TEST_PAIR]
    k_va = int((va.INSPECT_FREQ_MONTHS_091 <= 12).sum())
    k_te = int((te.INSPECT_FREQ_MONTHS_091 <= 12).sum())
    log(f"k: validation {k_va:,} | test {k_te:,}")
    train_pairs = sorted(y for y in pairs if y < VAL_PAIR)
    windows = [w for w in WINDOWS if w <= len(train_pairs)]

    def train_set(w):
        tr = pd.concat([pairs[y] for y in train_pairs[-w:]], ignore_index=True)
        if args.fast or args.smoke:
            tr = tr.sample(frac=0.05 if args.smoke else 0.3, random_state=SEED)
        return tr

    # (a) choose training window W - default XGBoost, compare validation PR-AUC
    base = dict(max_depth=6, learning_rate=0.1, min_child_weight=1, scale_pos_weight=1)
    best_w, best_ap = None, -1
    for w in windows:
        tr = train_set(w); enc = Encoder().fit(tr)
        t0 = time.time()
        m = fit_xgb(enc.xgb(tr), tr.y.values, enc.xgb(va), va.y.values, base)
        s = m.predict_proba(enc.xgb(va))[:, 1]; r = metrics(va.y.values, s, k_va)
        note({"step": "window W", "model": "XGBoost", "window": w, "n_train": len(tr),
              "params": json.dumps({**base, "trees": m.best_iteration + 1}),
              "val_PR_AUC": r["PR_AUC"], "val_ROC_AUC": r["ROC_AUC"],
              "val_recall@k": r["recall@k"], "sec": round(time.time() - t0)})
        log(f"window W={w}: train {len(tr):,} | validation PR-AUC {r['PR_AUC']:.4f}")
        if r["PR_AUC"] > best_ap:
            best_w, best_ap = w, r["PR_AUC"]
    log(f"-> training window W={best_w}")
    tr = train_set(best_w); enc = Encoder().fit(tr)
    Xtr, Xva, Xte = enc.xgb(tr), enc.xgb(va), enc.xgb(te)
    ytr, yva, yte = tr.y.values, va.y.values, te.y.values

    # (b) XGBoost grid - validation PR-AUC
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    grid = [dict(max_depth=d, learning_rate=0.1, min_child_weight=c, scale_pos_weight=w)
            for d in (4, 6, 8) for c in (1, 20) for w in (1, round(spw, 2))]
    if args.smoke:
        grid = grid[:1]
    best_x, best_xp = None, None
    for gp in grid:
        t0 = time.time(); m = fit_xgb(Xtr, ytr, Xva, yva, gp)
        s = m.predict_proba(Xva)[:, 1]; r = metrics(yva, s, k_va)
        note({"step": "XGB grid", "model": "XGBoost", "window": best_w, "n_train": len(tr),
              "params": json.dumps({**gp, "trees": m.best_iteration + 1}),
              "val_PR_AUC": r["PR_AUC"], "val_ROC_AUC": r["ROC_AUC"],
              "val_recall@k": r["recall@k"], "sec": round(time.time() - t0)})
        log(f"XGB {gp} -> {r['PR_AUC']:.4f} ({m.best_iteration + 1} trees)")
        if best_x is None or r["PR_AUC"] > best_x[1]:
            best_x, best_xp = (m, r["PR_AUC"]), gp
    # one more run with a lower learning rate (early stopping sets the number of trees)
    gp = {**best_xp, "learning_rate": 0.05}
    t0 = time.time(); m = fit_xgb(Xtr, ytr, Xva, yva, gp)
    s = m.predict_proba(Xva)[:, 1]; r = metrics(yva, s, k_va)
    note({"step": "XGB learning rate", "model": "XGBoost", "window": best_w, "n_train": len(tr),
          "params": json.dumps({**gp, "trees": m.best_iteration + 1}),
          "val_PR_AUC": r["PR_AUC"], "val_ROC_AUC": r["ROC_AUC"],
          "val_recall@k": r["recall@k"], "sec": round(time.time() - t0)})
    if r["PR_AUC"] > best_x[1]:
        best_x, best_xp = (m, r["PR_AUC"]), gp
    xgbm = best_x[0]
    log(f"-> XGBoost {best_xp} | validation PR-AUC {best_x[1]:.4f}")

    # (c) logistic regression (B3) and MLP - same inputs, one-hot + standardized
    Dtr, Dva, Dte = enc.dense(tr), enc.dense(va), enc.dense(te)
    from sklearn.linear_model import LogisticRegression
    best_l = None
    for C in (0.01, 1.0):
        t0 = time.time()
        lr = LogisticRegression(C=C, max_iter=300).fit(Dtr, ytr)
        s = lr.predict_proba(Dva)[:, 1]; r = metrics(yva, s, k_va)
        note({"step": "B3 logistic", "model": "Logistic", "window": best_w, "n_train": len(tr),
              "params": json.dumps({"C": C}), "val_PR_AUC": r["PR_AUC"],
              "val_ROC_AUC": r["ROC_AUC"], "val_recall@k": r["recall@k"],
              "sec": round(time.time() - t0)})
        if best_l is None or r["PR_AUC"] > best_l[1]:
            best_l = (lr, r["PR_AUC"])
    best_m = None
    mlp_grid = [(h, d, l) for h in ([128, 64], [256, 128, 64]) for d in (0.0, 0.2) for l in (1e-3, 3e-4)]
    if args.smoke:
        mlp_grid = mlp_grid[:1]
    for hidden, dropout, lrate in mlp_grid:
        if True:
            if True:
                t0 = time.time()
                net, hist = fit_mlp(Dtr, ytr, Dva, yva, hidden, dropout, lrate,
                                    max_epochs=2 if args.smoke else 30)
                s = predict_mlp(net, Dva); r = metrics(yva, s, k_va)
                prm = {"hidden": hidden, "dropout": dropout, "lr": lrate,
                       "epochs_run": len(hist), "best_epoch": int(np.argmax(hist)) + 1}
                note({"step": "MLP grid", "model": "MLP", "window": best_w, "n_train": len(tr),
                      "params": json.dumps(prm), "val_PR_AUC": r["PR_AUC"],
                      "val_ROC_AUC": r["ROC_AUC"], "val_recall@k": r["recall@k"],
                      "sec": round(time.time() - t0)})
                log(f"MLP {prm} -> {r['PR_AUC']:.4f}")
                if best_m is None or r["PR_AUC"] > best_m[1]:
                    best_m = (net, r["PR_AUC"], prm)

    # (d) test - the 2024->2025 pair is used for the first time here
    scores_va = {"B1 no drop (all)": np.zeros(len(va)), "B2 higher rating first": va.low.values,
                 "B3 logistic": best_l[0].predict_proba(Dva)[:, 1],
                 "XGBoost": xgbm.predict_proba(Xva)[:, 1], "MLP": predict_mlp(best_m[0], Dva)}
    scores_te = {"B1 no drop (all)": np.zeros(len(te)), "B2 higher rating first": te.low.values,
                 "B3 logistic": best_l[0].predict_proba(Dte)[:, 1],
                 "XGBoost": xgbm.predict_proba(Xte)[:, 1], "MLP": predict_mlp(best_m[0], Dte)}
    elig = (te.low >= 5).values
    rows = []
    for name in scores_te:
        s_va, s_te = scores_va[name], scores_te[name]
        r = metrics(yte, s_te, k_te)
        thr, f1v = best_f1_threshold(yva, s_va) if np.unique(s_va).size > 1 else (np.inf, 0.0)
        rp = metrics(te.y_poor.values[elig], s_te[elig], k_te) if np.unique(s_te).size > 1 else \
            {"PR_AUC": float(te.y_poor.values[elig].mean()), "ROC_AUC": 0.5}
        rows.append({"model": name, "PR_AUC": r["PR_AUC"], "ROC_AUC": r["ROC_AUC"],
                     "recall@k": r["recall@k"],
                     "F1 (validation threshold)": f1_at(yte, s_te, thr) if np.isfinite(thr) else 0.0,
                     "poor_PR_AUC": rp["PR_AUC"], "poor_ROC_AUC": rp["ROC_AUC"],
                     "poor_recall@k (full ranking)": recall_at_k(te.y_poor.values, s_te, k_te,
                                                         reps=20 if name.startswith("B") else 1)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "test_metrics.csv"), index=False, encoding="utf-8-sig")
    log("\n" + res.round(4).to_string(index=False))

    # k = 1-30% curve
    ks = np.arange(1, 31) / 100
    curve = pd.DataFrame({"k_frac": ks})
    for name, s in scores_te.items():
        curve[name] = [recall_at_k(yte, s, int(f * len(te)), reps=5 if name.startswith("B") else 1)
                       for f in ks]
    curve["perfect model"] = [min(1.0, int(f * len(te)) / yte.sum()) for f in ks]
    curve.to_csv(os.path.join(OUT, "recall_curve.csv"), index=False, encoding="utf-8-sig")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for c in curve.columns[1:]:
            ax.plot(curve.k_frac * 100, curve[c] * 100, label=c,
                    ls="--" if c.startswith(("B", "perfect")) else "-")
        ax.axvline(k_te / len(te) * 100, color="gray", lw=0.8)
        ax.set_xlabel("Top-k bridges inspected (%)"); ax.set_ylabel("Drops captured (%)")
        ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(os.path.join(OUT, "recall_curve.png"), dpi=150)
    except Exception as e:
        log("plot failed", e)

    # feature importance + failure cases
    imp = pd.Series(xgbm.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    imp.to_csv(os.path.join(OUT, "xgb_importance_gain.csv"), header=["gain"], encoding="utf-8-sig")
    te2 = te[["key", "STATE_CODE_001", "low", "low_n", "AGE", "YEARS_SINCE_RECON",
              "INSPECT_FREQ_MONTHS_091", "PREV_CHANGE", "y", "y_poor"]].copy()
    te2["score_xgb"] = scores_te["XGBoost"]
    te2["rank"] = te2.score_xgb.rank(ascending=False, method="first")
    te2["in_top_k"] = te2["rank"] <= k_te
    grp = []
    for name, mask in {"all": np.ones(len(te2), bool),
                       "reconstructed within 2 years": (te2.YEARS_SINCE_RECON <= 2).values,
                       "1-point drop": ((te2.low - te2.low_n) == 1).values,
                       "drop of 2+ points": ((te2.low - te2.low_n) >= 2).values,
                       "current rating >=7": (te2.low >= 7).values,
                       "current rating 5-6": te2.low.between(5, 6).values,
                       "current rating <=4": (te2.low <= 4).values}.items():
        sub = te2[mask & (te2.y == 1).values]
        grp.append({"group": name, "drops": len(sub),
                    "share in top k": float(sub.in_top_k.mean()) if len(sub) else np.nan})
    pd.DataFrame(grp).to_csv(os.path.join(OUT, "failure_groups.csv"), index=False,
                             encoding="utf-8-sig")
    st = te2[te2.y == 1].groupby("STATE_CODE_001").in_top_k.agg(["size", "mean"]) \
        .rename(columns={"size": "drops", "mean": "captured in top k"}).sort_values("drops", ascending=False)
    st.to_csv(os.path.join(OUT, "failure_by_state.csv"), encoding="utf-8-sig")
    te2[(te2.y == 1)].nsmallest(200, "score_xgb").to_csv(
        os.path.join(OUT, "missed_drops_top200.csv"), index=False, encoding="utf-8-sig")

    # drops that reverse the next year (a 2023->2024 drop that recovers in 2025)
    if (VAL_PAIR + 2) in years:
        nxt = years[VAL_PAIR + 2][["key", "low"]].rename(columns={"low": "low_nn"})
        v2 = va[["key", "low", "low_n", "y"]].merge(nxt, on="key", how="left")
        v2["score"] = scores_va["XGBoost"]
        v2["top"] = v2.score.rank(ascending=False, method="first") <= k_va
        dr = v2[v2.y == 1]
        rev = dr.low_nn > dr.low_n
        pd.DataFrame([{"validation drops": len(dr), "reversed next year": int(rev.sum()),
                       "top-k capture of reversed drops": float(dr[rev].top.mean()),
                       "top-k capture of kept drops": float(dr[~rev].top.mean())}]).to_csv(
            os.path.join(OUT, "reversal_check.csv"), index=False, encoding="utf-8-sig")

    # compare with a random split (bridge-year records at random 80/20, as in Fard & Fard 2024) - same XGBoost setting
    # shows how much the score is inflated compared with the time split (past -> future)
    pool = pd.concat([pairs[y] for y in train_pairs[-best_w:]] + [va, te], ignore_index=True)
    if args.fast or args.smoke:
        pool = pool.sample(frac=0.05 if args.smoke else 0.3, random_state=SEED)
    rng = np.random.default_rng(SEED)
    u = rng.random(len(pool))
    ptr, pes, pte = pool[u < 0.72], pool[(u >= 0.72) & (u < 0.8)], pool[u >= 0.8]   # train 72 | early stopping 8 | test 20
    enc_r = Encoder().fit(ptr)
    m_r = fit_xgb(enc_r.xgb(ptr), ptr.y.values, enc_r.xgb(pes), pes.y.values, best_xp)
    s_r = m_r.predict_proba(enc_r.xgb(pte))[:, 1]
    k_r = int(round(len(pte) * k_te / len(te)))
    r_rand = metrics(pte.y.values, s_r, k_r)
    r_time = res[res.model == "XGBoost"].iloc[0]
    same_bridge = float(pte.key.isin(set(ptr.key)).mean())
    pd.DataFrame([{"split": "time (past pairs -> 2024->2025)", "PR_AUC": float(r_time.PR_AUC),
                   "ROC_AUC": float(r_time.ROC_AUC), "recall@k": float(r_time["recall@k"]),
                   "share of test bridges also in training": np.nan},
                  {"split": "random 80/20 (record level)", "PR_AUC": r_rand["PR_AUC"],
                   "ROC_AUC": r_rand["ROC_AUC"], "recall@k": r_rand["recall@k"],
                   "share of test bridges also in training": same_bridge}]).to_csv(
        os.path.join(OUT, "random_split_check.csv"), index=False, encoding="utf-8-sig")
    log(f"random split PR-AUC {r_rand['PR_AUC']:.4f} vs time split {float(r_time.PR_AUC):.4f} "
        f"({same_bridge:.0%} of test bridges also appear in training)")

    info = {"run": time.strftime("%Y-%m-%d %H:%M:%S"), "fast": args.fast, "window": best_w,
            "train_pairs": train_pairs[-best_w:], "val_pair": VAL_PAIR, "test_pair": TEST_PAIR,
            "k_val": k_va, "k_test": k_te, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            "xgb_best": {**best_xp, "trees": int(xgbm.best_iteration + 1)},
            "mlp_best": best_m[2], "inputs": file_info([os.path.join(DATA, f"{y}.zip") for y in yrs])}
    with open(os.path.join(OUT, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    log("done - results in", OUT)


if __name__ == "__main__":
    main()
