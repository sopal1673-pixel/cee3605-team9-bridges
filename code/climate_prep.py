# -*- coding: utf-8 -*-
"""
Preparation for the climate experiments (2026-12-07)
  1) Read only the county code (Item 3) from the yearly NBI zips → table of key → 5-digit FIPS (../data/cache/county_YYYY.pkl)
  2) Bridge latitude/longitude → distance in km to the nearest coastline (Natural Earth 10m) (../data/cache/coast_km.pkl)
The yearly climate aggregate is ../data/climate/county_year_2013_2025.csv (county-level NOAA nClimGrid-Daily)
"""
import os, sys, json, zipfile
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from pipeline import DATA, CACHE, load_year, log

from pipeline import DATA_ROOT
COAST = os.path.join(DATA_ROOT, "coast", "ne_10m_coastline.geojson")


def county_year(y):
    cp = os.path.join(CACHE, f"county_{y}.pkl")
    if os.path.exists(cp):
        return pd.read_pickle(cp)
    z = zipfile.ZipFile(os.path.join(DATA, f"{y}.zip")); name = z.namelist()[0]
    keep = {"STATE_CODE_001", "STRUCTURE_NUMBER_008", "RECORD_TYPE_005A", "COUNTY_CODE_003"}
    df = pd.read_csv(z.open(name), usecols=lambda c: c.strip("'\" ") in keep, dtype=str,
                     encoding="latin1", quotechar="'")
    df.columns = [c.strip("'\" ") for c in df.columns]
    df = df.apply(lambda s: s.str.strip())
    df = df[df.RECORD_TYPE_005A == "1"]
    df["key"] = df.STATE_CODE_001 + "|" + df.STRUCTURE_NUMBER_008
    df["fips"] = df.STATE_CODE_001.str.zfill(2) + df.COUNTY_CODE_003.str.zfill(3)
    df = df[["key", "fips"]].drop_duplicates("key")
    df.to_pickle(cp)
    log(f"  {y}: county codes {len(df):,}")
    return df


def coast_km(latlon):
    from scipy.spatial import cKDTree
    g = json.load(open(COAST, encoding="utf-8"))
    pts = []
    for f in g["features"]:
        geom = f["geometry"]
        lines = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
        for ln in lines:
            pts.extend(ln)
    pts = np.array(pts, dtype="float64")
    # around North America only (for speed)
    pts = pts[(pts[:, 0] > -180) & (pts[:, 0] < -50) & (pts[:, 1] > 10) & (pts[:, 1] < 75)]

    def xyz(lon, lat):
        lo, la = np.radians(lon), np.radians(lat)
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    tree = cKDTree(xyz(pts[:, 0], pts[:, 1]))
    ok = latlon.LAT.notna() & latlon.LON.notna()
    # NBI records west longitude as positive → make it negative
    lon = -latlon.LON[ok].abs().values; lat = latlon.LAT[ok].values
    d, _ = tree.query(xyz(lon, lat))
    km = 2 * 6371.0 * np.arcsin(np.clip(d / 2, 0, 1))
    out = pd.Series(np.nan, index=latlon.index, dtype="float32")
    out[ok] = km
    log(f"  coastline points {len(pts):,} · bridges {ok.sum():,} · median distance {np.median(km):.0f}km")
    return out


if __name__ == "__main__":
    yrs = sorted(int(f[:4]) for f in os.listdir(DATA) if f.endswith(".zip") and f[:4].isdigit())
    for y in yrs:
        county_year(y)
    cp = os.path.join(CACHE, "coast_km.pkl")
    if not os.path.exists(cp):
        ll = pd.concat([load_year(y)[["key", "LAT", "LON"]] for y in yrs]).dropna() \
            .drop_duplicates("key", keep="last").reset_index(drop=True)
        ll["coast_km"] = coast_km(ll)
        ll[["key", "coast_km"]].to_pickle(cp)
    c = pd.read_pickle(cp)
    print(c.coast_km.describe().round(1).to_string())
