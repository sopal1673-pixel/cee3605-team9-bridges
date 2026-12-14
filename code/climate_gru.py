# -*- coding: utf-8 -*-
"""
Minimal climate experiment — GRU (sequence of each bridge's past 5 years) with vs without climate inputs (2026-12-07)
  For each pair y (y→y+1), the records of the five years y-4 … y are fed in order
    Per year: lowest rating and 4 component ratings (÷9) · record present · re-inspected or not · (climate variants only) 6 climate values for the 12 months before that year's inspection month
  + static inputs (same one-hot encoding and standardization as the pipeline MLP · climate variants add normals, distance to coast, previous 12 months)
  Last GRU hidden state + static MLP → drop probability · early stopping on validation PR-AUC · test 2024→2025
  Variants: G0 no climate · G2 climate (predictable inputs only) · G3 G2 + exposure between inspections (for causal interpretation)
Usage: python climate_gru.py [number of seeds, default 2]
"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import pipeline as P
from climate_feats import Climate, N_F, P_F, E_F, VARS
from climate_exp import build
from sklearn.metrics import average_precision_score

OUT = os.path.join(P.RESULTS, "climate"); os.makedirs(OUT, exist_ok=True)
BASE_NUMF = list(P.NUMF)
L = 5
STEP_BASE = ["low", "DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060", "CULVERT_COND_062"]
VARIANTS = {"G0 no climate": dict(seq_clim=False, extra=[]),
            "G2 climate(known in advance)": dict(seq_clim=True, extra=N_F + P_F),
            "G3 +between-inspection exposure": dict(seq_clim=True, extra=N_F + P_F + E_F + ["E_MONTHS"])}


def year_steps():
    """Yearly bridge records → values for one sequence step (indexed by key)"""
    cp = os.path.join(P.CACHE, "seq_steps.pkl")
    if os.path.exists(cp):
        return pd.read_pickle(cp)
    cl = Climate(); out = {}
    prev_date = None
    for y in range(2015, 2025):
        d = P.load_year(y)[["key", "DATE_OF_INSPECT_090"] + STEP_BASE].copy()
        cty = pd.read_pickle(os.path.join(P.CACHE, f"county_{y}.pkl")).set_index("key").fips
        ci = cl.fips.get_indexer(cty.reindex(d.key.values).fillna("x"))
        ma = cl.month_index(d.DATE_OF_INSPECT_090).values.astype("float64")
        for v in VARS:
            d[f"S_{v}"] = cl.window(ci, ma - 12, ma, v)
        d = d.set_index("key")
        d["re"] = np.nan if prev_date is None else \
            (prev_date.reindex(d.index) != d.DATE_OF_INSPECT_090).astype("float32")
        prev_date = d.DATE_OF_INSPECT_090
        out[y] = d.drop(columns="DATE_OF_INSPECT_090")
        P.log(f"  sequence cells {y}: {len(d):,}")
    pd.to_pickle(out, cp)
    return out


def make_seq(df, steps, seq_clim, stats=None):
    feats = STEP_BASE + ["re"] + ([f"S_{v}" for v in VARS] if seq_clim else [])
    X = np.zeros((len(df), L, len(feats) + 1), "float32")
    for j in range(L):
        for y in df.pair.unique():
            idx = np.where(df.pair.values == y)[0]
            t = y - (L - 1) + j
            s = steps[t].reindex(df.key.values[idx])
            have = s["low"].notna().values
            X[idx, j, -1] = have
            for f_i, f in enumerate(feats):
                X[idx, j, f_i] = s[f].values
    if stats is None:                                 # standardization statistics are set from the training data
        stats = {}
        for f_i, f in enumerate(feats):
            v = X[:, :, f_i][X[:, :, -1] > 0]
            v = v[np.isfinite(v)]
            stats[f] = (0.0, 9.0) if f in STEP_BASE else ((0.0, 1.0) if f == "re" else (float(v.mean()), float(v.std() or 1)))
    for f_i, f in enumerate(feats):
        mu, sd = stats[f]
        a = (X[:, :, f_i] - mu) / sd
        X[:, :, f_i] = np.where(np.isfinite(a), a, 0)
    return X, stats


def fit(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, max_epochs=25, patience=4, batch=4096):
    import torch, torch.nn as nn
    torch.manual_seed(seed); torch.set_num_threads(os.cpu_count())

    class Net(nn.Module):
        def __init__(s, dq, ds):
            super().__init__()
            s.gru = nn.GRU(dq, 64, batch_first=True)
            s.st = nn.Sequential(nn.Linear(ds, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU())
            s.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(s, q, x):
            _, h = s.gru(q)
            return s.head(torch.cat([h[-1], s.st(x)], 1)).squeeze(1)

    net = Net(seq_tr.shape[2], st_tr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    Q, X, Y = torch.from_numpy(seq_tr), torch.from_numpy(st_tr), torch.from_numpy(ytr.astype("float32"))
    g = torch.Generator().manual_seed(seed)
    best, state, bad, hist = -1, None, 0, []
    for ep in range(max_epochs):
        net.train(); perm = torch.randperm(len(Q), generator=g)
        for i in range(0, len(Q), batch):
            b = perm[i:i + batch]
            opt.zero_grad(); loss = lossf(net(Q[b], X[b]), Y[b]); loss.backward(); opt.step()
        sv = predict(net, seq_va, st_va); ap = average_precision_score(yva, sv); hist.append(ap)
        P.log(f"    epoch {ep + 1}: val PR-AUC {ap:.4f}")
        if ap > best + 1e-4:
            best, bad, state = ap, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    return net, hist


def predict(net, q, x, batch=65536):
    import torch
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(q), batch):
            out.append(torch.sigmoid(net(torch.from_numpy(q[i:i + batch]), torch.from_numpy(x[i:i + batch]))).numpy())
    return np.concatenate(out)


def main():
    nseed = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    d = build()
    steps = year_steps()
    tr = d[d.pair.isin([2020, 2021, 2022])].reset_index(drop=True)
    va = d[d.pair == 2023].reset_index(drop=True)
    te = d[d.pair == 2024].reset_index(drop=True)
    k_te = int((te.INSPECT_FREQ_MONTHS_091 <= 12).sum())
    rows, scores = [], {}
    for name, cfg in VARIANTS.items():
        P.NUMF = BASE_NUMF + cfg["extra"]
        enc = P.Encoder().fit(tr)
        Str, Sva, Ste = enc.dense(tr), enc.dense(va), enc.dense(te)
        Qtr, stats = make_seq(tr, steps, cfg["seq_clim"])
        Qva, _ = make_seq(va, steps, cfg["seq_clim"], stats)
        Qte, _ = make_seq(te, steps, cfg["seq_clim"], stats)
        P.log(f"{name}: sequence {Qtr.shape} · static {Str.shape}")
        ss = []
        for sd in range(nseed):
            t0 = time.time()
            net, hist = fit(Qtr, Str, tr.y.values, Qva, Sva, va.y.values, sd)
            s = predict(net, Qte, Ste); ss.append(s)
            r = P.metrics(te.y.values, s, k_te)
            rows.append({"variant": name, "seed": sd, "epochs": len(hist), "val_PR_AUC": max(hist),
                         "test_PR_AUC": r["PR_AUC"], "test_ROC_AUC": r["ROC_AUC"],
                         "test_recall@k": r["recall@k"], "sec": round(time.time() - t0)})
            P.log(f"{name} seed{sd}: test PR-AUC {r['PR_AUC']:.4f} · ROC {r['ROC_AUC']:.4f} · recall@k {r['recall@k']:.4f}")
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "gru_runs.csv"), index=False, encoding="utf-8-sig")
        scores[name] = np.mean(ss, axis=0)
        del Str, Sva, Ste, Qtr, Qva, Qte
    runs = pd.DataFrame(rows)
    summ = runs.groupby("variant", sort=False)[["val_PR_AUC", "test_PR_AUC", "test_ROC_AUC", "test_recall@k"]] \
        .agg(["mean", "std"]).round(4)
    summ.to_csv(os.path.join(OUT, "gru_summary.csv"), encoding="utf-8-sig")
    P.log("\n" + summ.to_string())
    y = te.y.values; rng = np.random.default_rng(0); n = len(te); names = list(VARIANTS)
    boot = {nm: [] for nm in names[1:]}
    for _ in range(200):
        i = rng.integers(0, n, n); b0 = average_precision_score(y[i], scores[names[0]][i])
        for nm in names[1:]:
            boot[nm].append(average_precision_score(y[i], scores[nm][i]) - b0)
    bt = pd.DataFrame([{"vs G0": nm,
                        "PR_AUC diff(point estimate)": average_precision_score(y, scores[nm]) - average_precision_score(y, scores[names[0]]),
                        "2.5%": np.percentile(v, 2.5), "97.5%": np.percentile(v, 97.5),
                        "diff>0 share": float(np.mean(np.array(v) > 0))} for nm, v in boot.items()])
    bt.to_csv(os.path.join(OUT, "gru_bootstrap_vs_G0.csv"), index=False, encoding="utf-8-sig")
    P.log("\n" + bt.round(4).to_string(index=False))
    np.save(os.path.join(OUT, "gru_test_scores.npy"), np.vstack([scores[nm] for nm in names]))
    P.log("done")


if __name__ == "__main__":
    main()
