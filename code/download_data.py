# -*- coding: utf-8 -*-
"""
Download every public input used by this project into <repo>/data (or $TEAM9_DATA).

  data/nbi/YYYY.zip        FHWA National Bridge Inventory, delimited all-states file, 2014-2025
                           2018+ : https://www.fhwa.dot.gov/bridge/nbi/YYYYhwybronefiledel.zip (saved as is)
                           2014-2017: https://www.fhwa.dot.gov/bridge/nbi/YYYYdel.zip holds one file per state;
                                      they are joined into one file with a single header (see repack_state_files)
  data/climate/raw/YYYYMM.parquet  NOAA nClimGrid-Daily, county level (EpiNOAA v1.0.0, AWS open data), 2013-2025
  data/coast/ne_10m_coastline.geojson  Natural Earth 10 m coastline

No login is needed. Total download is about 0.8 GB.

Usage
  python download_data.py            # everything
  python download_data.py --nbi-only # only the NBI files (enough for pipeline.py, exp_*.py, decision_*.py)
"""
import os, sys, io, zipfile, argparse, urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.environ.get("TEAM9_DATA", os.path.join(BASE, "..", "data")))
NBI_YEARS = range(2014, 2026)
CLIM_YEARS = range(2013, 2026)
UA = {"User-Agent": "Mozilla/5.0 (team9-nbi-course-project)"}


def get(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print("  have", os.path.basename(dest))
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(tmp, dest)
    print("  got ", os.path.basename(dest), os.path.getsize(dest), "bytes")


def repack_state_files(src_zip, year):
    """Join the per-state text files of an older NBI year into one text (one header, LF line ends).
    Non-text members (e.g. an .xlsx readme) are skipped."""
    z = zipfile.ZipFile(src_zip)
    out, header = [], None
    for name in z.namelist():
        if not name.lower().endswith(".txt"):
            continue
        lines = z.read(name).splitlines()
        if not lines:
            continue
        if header is None:
            header = lines[0]
            out.append(header)
        body = lines[1:] if lines[0].startswith(b"STATE_CODE_001") else lines
        out.extend(l for l in body if l.strip())
    return b"\n".join(out) + b"\n", f"{year}HwyBridgesDelimitedAllStates_repacked.txt"


def nbi():
    d = os.path.join(ROOT, "nbi")
    os.makedirs(d, exist_ok=True)
    for y in NBI_YEARS:
        dest = os.path.join(d, f"{y}.zip")
        if y >= 2018:
            get(f"https://www.fhwa.dot.gov/bridge/nbi/{y}hwybronefiledel.zip", dest)
        else:
            if os.path.exists(dest):
                print("  have", os.path.basename(dest))
                continue
            raw = os.path.join(d, "_original", f"{y}del.zip")
            get(f"https://www.fhwa.dot.gov/bridge/nbi/{y}del.zip", raw)
            text, name = repack_state_files(raw, y)
            with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr(name, text)
            print("  repacked", os.path.basename(dest), text.count(b"\n") - 1, "rows")


def climate():
    for y in CLIM_YEARS:
        for m in range(1, 13):
            ym = f"{y}{m:02d}"
            url = ("https://noaa-nclimgrid-daily-pds.s3.amazonaws.com/EpiNOAA/v1-0-0/parquet/cty/"
                   f"YEAR={y}/STATUS=scaled/{ym}.parquet")
            get(url, os.path.join(ROOT, "climate", "raw", f"{ym}.parquet"))
    get("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_coastline.geojson",
        os.path.join(ROOT, "coast", "ne_10m_coastline.geojson"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbi-only", action="store_true")
    a = ap.parse_args()
    print("data folder:", ROOT)
    nbi()
    if not a.nbi_only:
        climate()
    print("done")
