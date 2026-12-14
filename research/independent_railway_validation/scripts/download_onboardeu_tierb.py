#!/usr/bin/env python3
"""Resumable downloader for representative balanced multi-class OnboardEU (Zenodo 16980643) HDF5 files."""
from __future__ import annotations
import concurrent.futures
import json
import time
from pathlib import Path
from download_external_candidates import BASE, META_DIR, download_one

TARGET_FILES = [
    "Y27_1545050.h5",      # Corrugation (~250 MB)
    "X1666_175050.h5",     # Broken rail (~253 MB)
    "Y457_545050.h5",      # Corrugation (~275 MB)
    "Y1066_1765050.h5",    # Rail joint (stitched Y1066 corridor, ~316 MB)
    "Y1066_1625050.h5",    # Rail joint (stitched Y1066 corridor, ~319 MB)
    "Y1066_1475050.h5",    # Rail joint (stitched Y1066 corridor, ~330 MB)
    "Y43_15050.h5",        # Worn frog / turnout (~399 MB)
    "Y596_4325050.h5",     # Squat (~426 MB)
    "Y42_235050.h5",       # Slab-to-ballast transition (~482 MB)
]

def main() -> None:
    t0 = time.time()
    meta = json.loads((META_DIR / "16980643.json").read_text(encoding="utf-8"))
    by_key = {f["key"]: f for f in meta.get("files", [])}
    jobs = []
    for k in TARGET_FILES:
        f = by_key[k]
        md5_exp = (f.get("checksum") or "").replace("md5:", "")
        jobs.append(("16980643", k, BASE / "onboardeu_16980643" / k, md5_exp, int(f["size"])))
    print(f"Downloading {len(jobs)} OnboardEU Tier-B sites ({sum(j[4] for j in jobs)/1e9:.3f} GB, max_workers=2)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for res in ex.map(lambda args: download_one(*args), jobs):
            name, ok, msg = res
            print(f"  [{'OK' if ok else 'FAIL'}] {name}: {msg}", flush=True)
    print(f"OnboardEU Tier-B download queue finished in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
