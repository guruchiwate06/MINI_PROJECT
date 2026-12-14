#!/usr/bin/env python3
"""Inspect all downloaded external candidate datasets on disk (17607068, 23436451, 17091186, 13161516, 20715840, 16368240)."""
from __future__ import annotations
import csv
import json
import sqlite3
import zipfile
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

BASE = Path(r"E:\Mini-Project\data\external_discovery")
OUT = Path(r"E:\Mini-Project\code\worktrees\MINI_PROJECT_indep_val\research\independent_railway_validation\evidence\external_candidates_byte_inspection.json")

def inspect_23436451() -> dict:
    zp = BASE / "zenodo_23436451/Dataset.zip"
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        sample_csvs = [n for n in names if n.endswith(".csv")][:5]
        md_files = [n for n in names if n.endswith(".md") or n.endswith(".txt")]
        hdrs = {}
        for sc in sample_csvs:
            with z.open(sc) as f:
                lines = [f.readline().decode("utf-8", errors="replace").strip() for _ in range(5)]
            hdrs[sc] = lines
    return {"zip_bytes": zp.stat().st_size, "n_members": len(names), "sample_headers": hdrs, "docs": md_files[:5]}

def inspect_17607068() -> dict:
    p = BASE / "zenodo_17607068/vibration_raw.csv"
    df = pd.read_csv(p, usecols=["TIMESTAMP", "LATITUDE", "LONGITUDE", "ACCEL_X", "ACCEL_Y", "ACCEL_Z"])
    ts = pd.to_datetime(df["TIMESTAMP"], utc=True)
    dt_s = ts.diff().dt.total_seconds().dropna()
    # Count unique timestamps per second
    per_sec = ts.dt.floor("s").value_counts()
    lat_span = float(df["LATITUDE"].max() - df["LATITUDE"].min())
    lon_span = float(df["LONGITUDE"].max() - df["LONGITUDE"].min())
    return {
        "bytes": p.stat().st_size,
        "rows": int(len(df)),
        "t_start": str(ts.min()),
        "t_end": str(ts.max()),
        "duration_min": round((ts.max() - ts.min()).total_seconds() / 60.0, 2),
        "samples_per_sec_median": int(per_sec.median()),
        "samples_per_sec_mean": round(float(per_sec.mean()), 2),
        "lat_min_max": [round(float(df["LATITUDE"].min()), 5), round(float(df["LATITUDE"].max()), 5)],
        "lon_min_max": [round(float(df["LONGITUDE"].min()), 5), round(float(df["LONGITUDE"].max()), 5)],
        "n_nan_accel": int(df[["ACCEL_X", "ACCEL_Y", "ACCEL_Z"]].isna().sum().sum()),
        "has_defect_labels": False,
        "notes": f"lat_span={lat_span:.3f} deg, lon_span={lon_span:.3f} deg (Madrid->Barcelona partial/route), 40 Hz (~40 samp/s), no track defect GT or chainage",
    }

def inspect_17091186() -> dict:
    zp = BASE / "zenodo_17091186/recordings.txt.zip"
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        first_txt = next((n for n in names if n.endswith(".txt")), None)
        head = []
        if first_txt:
            with z.open(first_txt) as f:
                head = [f.readline().decode("utf-8", errors="replace").strip() for _ in range(10)]
    return {"zip_bytes": zp.stat().st_size, "n_members": len(names), "members": names[:10], "head_lines": head}

def inspect_16368240_full() -> dict:
    gpkg = BASE / "onboardeu_georef_16368240/braunschweig_port_railway_network.gpkg"
    con = sqlite3.connect(str(gpkg))
    cols = [r[1] for r in con.execute("PRAGMA table_info(braunschweig_port_railway_network)").fetchall()]
    nrows = con.execute("SELECT COUNT(*) FROM braunschweig_port_railway_network").fetchone()[0]
    con.close()
    p_raw = BASE / "onboardeu_georef_16368240/onboardeu_001.h5"
    p_geo = BASE / "onboardeu_georef_16368240/onboardeu_001_georef.h5"
    with h5py.File(p_raw, "r") as f:
        j0 = f["journey_00"]
        imu_cols = list(j0["IMU"].dtype.names) if isinstance(j0["IMU"], h5py.Dataset) else list(j0["IMU"].keys())
        imu_len = len(j0["IMU"])
        gnss_cols = list(j0["GNSS"].dtype.names) if isinstance(j0["GNSS"], h5py.Dataset) else list(j0["GNSS"].keys())
        gnss_len = len(j0["GNSS"])
        sp_max = float(np.nanmax(j0["GNSS"]["speed_m_s"])) if "speed_m_s" in gnss_cols else None
    with h5py.File(p_geo, "r") as fg:
        g0 = fg["journey_00"]
        geo_dtype = list(g0.dtype.names) if isinstance(g0, h5py.Dataset) else list(g0.keys())
        geo_len = len(g0)
    return {
        "gpkg_rows": nrows, "gpkg_cols": cols,
        "imu_cols": imu_cols, "imu_len_j00": imu_len,
        "gnss_cols": gnss_cols, "gnss_len_j00": gnss_len, "j00_gnss_max_speed_mps": sp_max,
        "georef_cols": geo_dtype, "georef_len_j00": geo_len,
    }

def main() -> None:
    out = {
        "23436451_bonded_irj": inspect_23436451(),
        "17607068_madrid_bcn": inspect_17607068(),
        "17091186_rec_zip": inspect_17091186(),
        "16368240_georef": inspect_16368240_full(),
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
