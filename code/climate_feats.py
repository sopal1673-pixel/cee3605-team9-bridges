# -*- coding: utf-8 -*-
"""Attach climate and coast variables (2026-12-07) — shared by climate_exp.py and climate_gru.py

Three groups of variables (all at county level · NOAA nClimGrid-Daily · values exist only for the 48 contiguous states + DC)
  N_* normals  : 2013–2019 annual mean (only years before the validation/test pairs → no future information) + COAST_KM (distance to coast)
  P_* previous 12 months : sum over the 12 months before the current inspection month (already known at prediction time)
  E_* exposure between inspections : actual climate from the current to the next inspection month, scaled to a 12-month basis
                     (weather up to the next inspection = unknown at prediction time → for "causal interpretation"; flagged separately in performance comparisons)
Daily definitions: freeze-thaw = tmin<0 & tmax>0 · freezing = tmax≤0 · hot day = tmax≥32 · heavy rain = precipitation≥25.4mm ·
             snow proxy = precipitation (mm) on days with daily mean ≤0℃
"""
import os
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.environ.get("TEAM9_DATA", os.path.join(BASE, "..", "data")))
CLIM = os.path.join(_ROOT, "climate")
CACHE = os.path.join(_ROOT, "cache")
M0 = (2013, 1)                     # month index 0
VARS = ["FT", "FRZ", "HOT", "HEAVY", "PRCP", "SNOW"]
N_F = ["COAST_KM"] + [f"N_{v}" for v in VARS] + ["N_TMIN"]
P_F = [f"P_{v}" for v in VARS]
E_F = [f"E_{v}" for v in VARS]


def monthly_table():
    cp = os.path.join(CLIM, "county_month_2013_2025.pkl")
    if os.path.exists(cp):
        return pd.read_pickle(cp)
    raw = os.path.join(CLIM, "raw")
    out = []
    for f in sorted(os.listdir(raw)):
        d = pd.read_parquet(os.path.join(raw, f), columns=["fips", "date", "tmax", "tmin", "tavg", "prcp"])
        d["date"] = pd.to_datetime(d["date"], errors="coerce")
        d = d.dropna(subset=["date"])
        for c in ["tmax", "tmin", "tavg", "prcp"]:
            d[c] = pd.to_numeric(d[c], errors="coerce").astype("float32")
        g = pd.DataFrame({"fips": d.fips,
                          "FT": ((d.tmin < 0) & (d.tmax > 0)).astype("int16"),
                          "FRZ": (d.tmax <= 0).astype("int16"),
                          "HOT": (d.tmax >= 32).astype("int16"),
                          "HEAVY": (d.prcp >= 25.4).astype("int16"),
                          "PRCP": d.prcp,
                          "SNOW": np.where(d.tavg <= 0, d.prcp, 0).astype("float32")})
        g = g.groupby("fips").sum().reset_index()
        g["m"] = (int(f[:4]) - M0[0]) * 12 + int(f[4:6]) - 1
        out.append(g)
    t = pd.concat(out, ignore_index=True)
    t.to_pickle(cp)
    return t


class Climate:
    def __init__(self):
        t = monthly_table()
        self.fips = pd.Index(sorted(t.fips.unique()))
        self.nm = int(t.m.max()) + 1
        ci = self.fips.get_indexer(t.fips)
        self.cum = {}
        for v in VARS:
            a = np.zeros((len(self.fips), self.nm), "float64")
            a[ci, t.m.values] = t[v].values
            self.cum[v] = np.concatenate([np.zeros((len(self.fips), 1)), a.cumsum(1)], axis=1)
        y = pd.read_csv(os.path.join(CLIM, "county_year_2013_2025.csv"), dtype={"fips": str})
        y = y[y.year <= 2019].groupby("fips").mean(numeric_only=True)
        self.norm = pd.DataFrame({"N_FT": y.ft_days, "N_FRZ": y.freeze_days, "N_HOT": y.hot_days,
                                  "N_HEAVY": y.heavy_days, "N_PRCP": y.prcp_mm,
                                  "N_SNOW": y.snow_proxy_mm, "N_TMIN": y.tmin_mean}).astype("float32")
        c = pd.read_pickle(os.path.join(CACHE, "coast_km.pkl"))
        c.loc[c.coast_km > 2000, "coast_km"] = np.nan      # outside the coordinate range (Guam etc.)
        self.coast = c.set_index("key").coast_km

    @staticmethod
    def month_index(s):
        """NBI inspection date MMYY (leading zero dropped) → month index"""
        v = s.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(4)
        mm = pd.to_numeric(v.str[:2], errors="coerce"); yy = pd.to_numeric(v.str[2:], errors="coerce")
        ok = mm.between(1, 12) & yy.notna()
        return ((2000 + yy - M0[0]) * 12 + mm - 1).where(ok)

    def window(self, ci, m0, m1, v):
        """Sum over months [m0, m1) for county ci · NaN if out of range or missing"""
        ok = (ci >= 0) & np.isfinite(m0) & np.isfinite(m1) & (m0 >= 0) & (m1 <= self.nm) & (m1 > m0)
        out = np.full(len(ci), np.nan, "float32")
        i = ci[ok]; a = m0[ok].astype(int); b = m1[ok].astype(int)
        out[ok] = self.cum[v][i, b] - self.cum[v][i, a]
        return out

    def attach(self, m, fips):
        """Attach N_, P_, E_ variables to pair table m (key · DATE_OF_INSPECT_090 · DATE_OF_INSPECT_090_n)"""
        m = m.copy()
        m["fips"] = fips.values
        ci = self.fips.get_indexer(m.fips.fillna("x"))
        ma = self.month_index(m.DATE_OF_INSPECT_090).values.astype("float64")
        mb = self.month_index(m.DATE_OF_INSPECT_090_n).values.astype("float64")
        for v in VARS:
            m[f"P_{v}"] = self.window(ci, ma - 12, ma, v)
            e = self.window(ci, ma, mb, v)
            m[f"E_{v}"] = e * 12 / np.where(mb > ma, mb - ma, np.nan)
        m["E_MONTHS"] = np.where(mb > ma, mb - ma, np.nan).astype("float32")
        n = self.norm.reindex(m.fips.values)
        for c in n.columns:
            m[c] = n[c].values
        m["COAST_KM"] = self.coast.reindex(m.key.values).values.astype("float32")
        return m
