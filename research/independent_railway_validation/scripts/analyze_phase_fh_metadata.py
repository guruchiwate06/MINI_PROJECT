#!/usr/bin/env python3
"""Analyze OnboardEU metadata corridors (16980643), Braunschweig GPKG (16368240), and Y617 physical speed/response profile."""
from __future__ import annotations
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
import h5py
import numpy as np

OUT = Path(r"E:\Mini-Project\code\worktrees\MINI_PROJECT_indep_val\research\independent_railway_validation\evidence\phase_fh_metadata_audit.json")
OV_CSV = Path(r"E:\Mini-Project\data\external_discovery\onboardeu_16980643\dataset_overview.csv")
Y617_H5 = Path(r"E:\Mini-Project\data\external_discovery\onboardeu_16980643\Y617_3285050.h5")
GPKG = Path(r"E:\Mini-Project\data\external_discovery\onboardeu_georef_16368240\braunschweig_port_railway_network.gpkg")

def main() -> None:
    rows = list(csv.DictReader(OV_CSV.open("r", encoding="utf-8")))
    prefixes = defaultdict(list)
    defect_counts = defaultdict(int)
    for r in rows:
        loc = r.get("location_identifier", r.get(list(r.keys())[0], ""))
        desc = r.get("location_description", "")
        pref = loc.split("_")[0]
        prefixes[pref].append({"location": loc, "description": desc, **{k: v for k, v in r.items() if k not in ("location_identifier", "location_description")}})
        dlow = desc.lower()
        if "corrugat" in dlow:
            defect_counts["corrugation"] += 1
        elif "squat" in dlow:
            defect_counts["squat"] += 1
        elif "joint" in dlow:
            defect_counts["joint"] += 1
        elif "broken" in dlow or "crack" in dlow:
            defect_counts["broken_rail"] += 1
        elif "frog" in dlow or "switch" in dlow:
            defect_counts["worn_frog"] += 1
        elif "transition" in dlow or "slab" in dlow:
            defect_counts["transition"] += 1
        else:
            defect_counts["other"] += 1

    # Y617 spatial bin profile [-50, +50] in 5m bins
    y617_bins = {}
    with h5py.File(Y617_H5, "r") as f:
        vg = f["vehicle06"]
        bins = list(range(-50, 50, 5))
        bin_acc = {b: {"speed": [], "vz_iqr": [], "vx_iqr": [], "vy_iqr": []} for b in bins}
        for jk in sorted(vg.keys()):
            ds = vg[jk]
            d = ds["distance"][:]
            sp = ds["speed"][:]
            lvz = ds["left_acc_vz"][:]
            rvz = ds["right_acc_vz"][:]
            lvx = ds["left_acc_vx"][:]
            lvy = ds["left_acc_vy"][:]
            for b in bins:
                m = (d >= b) & (d < b + 5)
                if np.sum(m) >= 50:
                    bin_acc[b]["speed"].append(float(np.mean(sp[m])))
                    bin_acc[b]["vz_iqr"].append(float(0.5 * ((np.quantile(lvz[m], 0.75) - np.quantile(lvz[m], 0.25)) + (np.quantile(rvz[m], 0.75) - np.quantile(rvz[m], 0.25)))))
                    bin_acc[b]["vx_iqr"].append(float(np.quantile(lvx[m], 0.75) - np.quantile(lvx[m], 0.25)))
                    bin_acc[b]["vy_iqr"].append(float(np.quantile(lvy[m], 0.75) - np.quantile(lvy[m], 0.25)))
        for b in bins:
            y617_bins[f"[{b},{b+5})"] = {
                "speed_mps": round(float(np.mean(bin_acc[b]["speed"])), 3) if bin_acc[b]["speed"] else None,
                "vz_iqr_mps2": round(float(np.mean(bin_acc[b]["vz_iqr"])), 3) if bin_acc[b]["vz_iqr"] else None,
                "vz_iqr_g": round(float(np.mean(bin_acc[b]["vz_iqr"])) / 9.80665, 4) if bin_acc[b]["vz_iqr"] else None,
            }

    # GPKG switch degree distribution
    con = sqlite3.connect(str(GPKG))
    edges = con.execute("SELECT fid, track_number, connected_start, connected_end FROM braunschweig_port_railway_network").fetchall()
    con.close()
    multi_conn = sum(1 for _, _, cs, ce in edges if (cs and "," in str(cs)) or (ce and "," in str(ce)))

    out = {
        "onboardeu_total_locations": len(rows),
        "overview_columns": list(rows[0].keys()) if rows else [],
        "defect_taxonomy_counts": dict(defect_counts),
        "multi_site_prefixes": {k: len(v) for k, v in prefixes.items() if len(v) > 1},
        "overview_rows": rows,
        "y617_5m_profile": y617_bins,
        "gpkg_edges": len(edges),
        "gpkg_switch_connected_edges": multi_conn,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("overview_columns:", out["overview_columns"])
    print("defect_counts:", out["defect_taxonomy_counts"])
    print("multi_site_prefixes:", out["multi_site_prefixes"])
    print("gpkg:", out["gpkg_edges"], "edges,", out["gpkg_switch_connected_edges"], "with multi-edge switch junctions")

if __name__ == "__main__":
    main()
