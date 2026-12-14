#!/usr/bin/env python3
"""
Resumable, rate-limit-friendly Zenodo candidate downloader (`-C -`, max_workers=2, retries).
Downloads Phase 1 priority small/medium inspection files first:
  - 16368240: onboardeu_001.h5 (13.5MB), onboardeu_001_georef.h5 (28.4MB)
  - 16980643: Y617_3285050.h5 (14.0MB) [+ metadata already cached]
  - 17607068: vibration_raw.csv (65.6MB)
  - 17091186: recordings.txt.zip (72.1MB)
  - 23436451: Dataset.zip (39.6MB)
  - 20715840: AminAI switch/crossing extracted feature dataset (if small)
"""
from __future__ import annotations
import concurrent.futures
import hashlib
import json
import subprocess
import time
from pathlib import Path

BASE = Path(r"E:\Mini-Project\data\external_discovery")
META_DIR = BASE / "zenodo_meta"

def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()

def download_one(rid: str, key: str, out: Path, expected_md5: str = "", expected_size: int = 0) -> tuple[str, bool, str]:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and expected_size and out.stat().st_size == expected_size:
        if not expected_md5 or md5_file(out) == expected_md5:
            return (f"{rid}/{key}", True, f"cached_verified ({expected_size}B)")
    part = out.with_suffix(out.suffix + ".part")
    # Also promote existing partial download if any non-.part truncated file exists? No, check .part size.
    urls = [
        f"https://zenodo.org/records/{rid}/files/{key}?download=1",
        f"https://zenodo.org/api/records/{rid}/files/{key}/content",
    ]
    last_err = ""
    for attempt in range(16):
        url = urls[attempt % 2]
        # Only resume if attempt > 0 or part exists and size < expected
        if part.exists() and expected_size and part.stat().st_size >= expected_size:
            part.unlink(missing_ok=True)
        cmd = [
            "curl.exe", "-4", "-f", "-L", "-C", "-",
            "--connect-timeout", "20", "--max-time", "3600",
            "--speed-limit", "5000", "--speed-time", "30",
            "-s", "-S", "-A", "RailVIVID-IndepVal/1.0",
            "-o", str(part), url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode == 0 and part.exists() and part.stat().st_size > 0:
            if not expected_size or part.stat().st_size == expected_size:
                if not expected_md5 or md5_file(part) == expected_md5:
                    part.replace(out)
                    return (f"{rid}/{key}", True, f"downloaded_verified ({out.stat().st_size}B, attempt={attempt+1})")
                else:
                    last_err = f"md5_mismatch {md5_file(part)} != {expected_md5}"
                    part.unlink(missing_ok=True)
            else:
                last_err = f"size_mismatch {part.stat().st_size} != {expected_size}"
        else:
            last_err = f"rc={res.returncode} {res.stderr.strip()[:120]}"
            if "404" in last_err:
                break
            if "HTTP error 416" in last_err or "416" in last_err:
                part.unlink(missing_ok=True)
        time.sleep(min(15, 2 + attempt))
    return (f"{rid}/{key}", False, last_err)

def main() -> None:
    t0 = time.time()
    jobs = []

    # Ordered small-to-large for fast progressive inspection!
    targets = [
        ("16980643", "onboardeu_16980643", 50_000_000),      # includes Y617_3285050.h5 (14MB) + docs
        ("16368240", "onboardeu_georef_16368240", 50_000_000), # onboardeu_001.h5 (13.5MB), georef.h5 (28.4MB), figures.zip (29.9MB)
        ("20715840", "zenodo_20715840", 100_000_000),        # AminAI extracted features (Scientific Reports 2026)
        ("23436451", "zenodo_23436451", 50_000_000),         # Bonded insulated joint (39.6MB)
        ("17607068", "zenodo_17607068", 80_000_000),         # vibration_raw.csv (65.6MB)
        ("17091186", "zenodo_17091186", 80_000_000),         # recordings.txt.zip (72.1MB)
    ]

    for rid, sub, max_sz in targets:
        mp = META_DIR / f"{rid}.json"
        if not mp.exists():
            continue
        dj = json.loads(mp.read_text(encoding="utf-8"))
        actual_rid = str(dj.get("id", rid))
        for f in sorted(dj.get("files", []), key=lambda x: int(x.get("size", 0))):
            sz = int(f.get("size", 0))
            if sz <= max_sz:
                md5_exp = (f.get("checksum") or "").replace("md5:", "")
                jobs.append((actual_rid, f["key"], BASE / sub / f["key"], md5_exp, sz))

    print(f"Queueing {len(jobs)} files (max_workers=2 against Zenodo to avoid 429)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for res in ex.map(lambda args: download_one(*args), jobs):
            name, ok, msg = res
            print(f"  [{'OK' if ok else 'FAIL'}] {name}: {msg}", flush=True)
    print(f"Finished queue in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
