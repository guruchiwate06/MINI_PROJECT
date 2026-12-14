#!/usr/bin/env python3
"""Deep byte-level inspection of downloaded OnboardEU HDF5 and GeoPackage files."""
from __future__ import annotations
import json
import sqlite3
from pathlib import Path
import h5py
import numpy as np
from scipy.signal import welch
from scipy.special import entr

OUT_JSON = Path(r"E:\Mini-Project\code\worktrees\MINI_PROJECT_indep_val\research\independent_railway_validation\evidence\onboardeu_sample_inspection.json")

def inspect_y617() -> dict:
    p = Path(r"E:\Mini-Project\data\external_discovery\onboardeu_16980643\Y617_3285050.h5")
    info = {"file": str(p), "size_bytes": p.stat().st_size, "vehicles": {}}
    with h5py.File(p, "r") as f:
        for vkey in sorted(f.keys()):
            vgrp = f[vkey]
            meta = json.loads(vgrp.attrs["metadata"]) if "metadata" in vgrp.attrs else {}
            jkeys = sorted(vgrp.keys())
            durations, fs_list, nan_counts = [], [], []
            d_mins, d_maxs, sp_means, rms_near, rms_far, iqr_near, iqr_far = [], [], [], [], [], [], []
            t0_list = []
            for jk in jkeys:
                jg = vgrp[jk]
                t = jg["time_seconds"][:]
                ut = jg["unixtime_seconds"][:]
                d = jg["distance"][:]
                sp = jg["speed"][:]
                dt = np.diff(t)
                fs = float(1.0 / np.median(dt)) if len(dt) > 0 else 0.0
                fs_list.append(fs)
                durations.append(float(t[-1] - t[0]))
                d_mins.append(float(np.min(d)))
                d_maxs.append(float(np.max(d)))
                sp_means.append(float(np.mean(sp)))
                t0_list.append(float(ut[0]))
                chans = []
                n_nan = 0
                for c in ["left_acc_vz", "right_acc_vz", "left_acc_vx", "right_acc_vx", "left_acc_vy", "right_acc_vy"]:
                    arr = jg[c][:]
                    n_nan += int(np.sum(~np.isfinite(arr)))
                    chans.append(arr)
                nan_counts.append(n_nan)
                sig = np.stack(chans, axis=0)  # (6, N)
                # Compare |d| <= 5m (defect centered at 0m; description says ~30m corrugation) vs |d| >= 30m
                m_near = np.abs(d) <= 10.0
                m_far = np.abs(d) >= 35.0
                if np.any(m_near) and np.any(m_far):
                    # VZ channels 0,1
                    vz_near = sig[:2, m_near]
                    vz_far = sig[:2, m_far]
                    rms_near.append(float(np.sqrt(np.mean(vz_near ** 2))))
                    rms_far.append(float(np.sqrt(np.mean(vz_far ** 2))))
                    iqr_near.append(float(np.mean(np.quantile(vz_near, 0.75, axis=1) - np.quantile(vz_near, 0.25, axis=1))))
                    iqr_far.append(float(np.mean(np.quantile(vz_far, 0.75, axis=1) - np.quantile(vz_far, 0.25, axis=1))))
            info["vehicles"][vkey] = {
                "n_journeys": len(jkeys),
                "sample_datasets": sorted(list(vgrp[jkeys[0]].dtype.names) if isinstance(vgrp[jkeys[0]], h5py.Dataset) else list(vgrp[jkeys[0]].keys())),
                "fs_median_hz": round(float(np.median(fs_list)), 3),
                "duration_min_max_s": [round(min(durations), 3), round(max(durations), 3)],
                "dist_min_max_m": [round(min(d_mins), 3), round(max(d_maxs), 3)],
                "speed_mean_min_max_mps": [round(min(sp_means), 3), round(max(sp_means), 3)],
                "total_nans": int(sum(nan_counts)),
                "unixtime_span_days": round((max(t0_list) - min(t0_list)) / 86400.0, 2),
                "vz_rms_near10m_mean_mps2": round(float(np.mean(rms_near)), 3) if rms_near else None,
                "vz_rms_far35m_mean_mps2": round(float(np.mean(rms_far)), 3) if rms_far else None,
                "vz_iqr_near10m_mean_mps2": round(float(np.mean(iqr_near)), 3) if iqr_near else None,
                "vz_iqr_far35m_mean_mps2": round(float(np.mean(iqr_far)), 3) if iqr_far else None,
                "location_description": meta.get("location_description"),
                "units_check": {k: meta.get(k, {}).get("unit") for k in ["left_acc_vz", "speed", "distance", "time_seconds"] if isinstance(meta.get(k), dict)},
            }
    return info

def inspect_georef() -> dict:
    p1 = Path(r"E:\Mini-Project\data\external_discovery\onboardeu_georef_16368240\onboardeu_001.h5")
    p2 = Path(r"E:\Mini-Project\data\external_discovery\onboardeu_georef_16368240\onboardeu_001_georef.h5")
    gpkg = Path(r"E:\Mini-Project\data\external_discovery\onboardeu_georef_16368240\braunschweig_port_railway_network.gpkg")
    res = {}
    for label, p in [("onboardeu_001", p1), ("onboardeu_001_georef", p2)]:
        with h5py.File(p, "r") as f:
            top = list(f.keys())
            first = f[top[0]]
            subkeys = list(first.keys()) if isinstance(first, h5py.Group) else []
            res[label] = {
                "size_bytes": p.stat().st_size,
                "n_top": len(top),
                "top_sample": top[:5],
                "first_attrs": {k: str(v)[:120] for k, v in first.attrs.items()},
                "subkeys": subkeys[:10],
            }
    con = sqlite3.connect(str(gpkg))
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    gpkg_info = {"tables": tables}
    if "edges" in tables:
        gpkg_info["n_edges"] = con.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        gpkg_info["edge_cols"] = [r[1] for r in con.execute("PRAGMA table_info(edges)").fetchall()]
    res["gpkg"] = gpkg_info
    con.close()
    return res

def main() -> None:
    out = {"Y617": inspect_y617(), "georef_16368240": inspect_georef()}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
