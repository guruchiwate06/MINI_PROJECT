#!/usr/bin/env python3
"""Verify integrity, sampling rate, NaN counts, speed distributions, and MD5s of all 9 OnboardEU Tier-B HDF5s after download."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np

ONB_DIR = Path(r"E:\Mini-Project\data\external_discovery\onboardeu_16980643")
META_JSON = Path(r"E:\Mini-Project\data\external_discovery\zenodo_meta\16980643.json")
OUT_JSON = Path(r"E:\Mini-Project\code\worktrees\MINI_PROJECT_indep_val\research\independent_railway_validation\evidence\onboardeu_tierb_qc.json")

TARGET_FILES = [
    "Y617_3285050.h5",
    "Y27_1545050.h5",
    "X1666_175050.h5",
    "Y457_545050.h5",
    "Y1066_1765050.h5",
    "Y1066_1625050.h5",
    "Y1066_1475050.h5",
    "Y43_15050.h5",
    "Y596_4325050.h5",
    "Y42_235050.h5",
]

def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()

def main() -> None:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    by_key = {f["key"]: f for f in meta.get("files", [])}
    rows = []
    for k in TARGET_FILES:
        p = ONB_DIR / k
        exp_sz = int(by_key[k]["size"])
        exp_md5 = (by_key[k].get("checksum") or "").replace("md5:", "")
        if not p.exists():
            rows.append({"file": k, "status": "missing"})
            continue
        act_sz = p.stat().st_size
        act_md5 = md5_file(p)
        with h5py.File(p, "r") as f:
            vehs = sorted(f.keys())
            n_j = sum(len(f[v].keys()) for v in vehs)
            vk0 = vehs[0]
            jk0 = sorted(f[vk0].keys())[0]
            ds0 = f[vk0][jk0]
            fs = round(float(1.0 / np.median(np.diff(ds0["time_seconds"][:]))), 2)
            nans = int(sum(np.sum(~np.isfinite(ds0[c][:])) for c in ("left_acc_vz", "right_acc_vz", "speed", "distance")))
            sp0 = float(np.mean(ds0["speed"][:]))
        rows.append({
            "file": k,
            "bytes": act_sz,
            "size_ok": act_sz == exp_sz,
            "md5_ok": act_md5 == exp_md5,
            "md5": act_md5,
            "n_vehicles": len(vehs),
            "n_journeys_total": n_j,
            "sample_fs_hz": fs,
            "sample_nans": nans,
            "sample_speed_mps": round(sp0, 2),
        })
    OUT_JSON.write_text(json.dumps({"files": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verified_ok": sum(1 for r in rows if r.get("md5_ok")), "total": len(rows)}, indent=2))

if __name__ == "__main__":
    main()
