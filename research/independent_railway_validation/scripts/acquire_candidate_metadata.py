#!/usr/bin/env python3
"""Fetch detailed Zenodo/Figshare/GitHub metadata & download tiny metadata + OnboardEU/candidate samples."""
from __future__ import annotations
import json
import subprocess
from pathlib import Path

BASE = Path(r"E:\Mini-Project\data\external_discovery")
META_DIR = BASE / "zenodo_meta"
META_DIR.mkdir(parents=True, exist_ok=True)

def curl_json(url: str, timeout: int = 15):
    cmd = ["curl.exe", "-4", "-s", "-L", "-m", str(timeout), "-H", "Accept: application/json", "-A", "RailVIVID-Audit/1.0", url]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout + 3)
    try:
        return json.loads(res.stdout)
    except Exception:
        return None

def curl_download(url: str, out: Path, timeout: int = 120) -> bool:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        return True
    cmd = ["curl.exe", "-4", "-f", "-L", "-s", "-m", str(timeout), "-o", str(out), url]
    res = subprocess.run(cmd, capture_output=True, timeout=timeout + 5)
    return res.returncode == 0 and out.exists()

# 1. Inspect additional Zenodo records
extra_rids = ["5732905", "13161516", "17864507", "6782319", "14864336", "1440978", "8369224", "13162335"]
for rid in extra_rids:
    p = META_DIR / f"{rid}.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else curl_json(f"https://zenodo.org/api/records/{rid}")
    if isinstance(d, dict) and "metadata" in d:
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        m = d["metadata"]
        files = [(f.get("key"), f.get("size")) for f in d.get("files", [])]
        desc = (m.get("description") or "").replace("\n", " ")[:260]
        print(f"[Zenodo {rid}] {m.get('title')} | files={files[:6]} | desc={desc}")

# 2. Check Figshare/4TU details
for label, url in [
    ("UP_24973911", "https://api.figshare.com/v2/articles/24973911"),
    ("RMIT_27439818", "https://api.figshare.com/v2/articles/27439818"),
    ("UOW_27845625", "https://api.figshare.com/v2/articles/27845625"),
    ("4TU_58033337", "https://data.4tu.nl/v2/articles?search=58033337"),
    ("4TU_285", "https://data.4tu.nl/v2/articles/2e329e76-5f48-4d7f-bd70-4bd6d3238846"),
]:
    d = curl_json(url)
    if isinstance(d, dict):
        files = [(f.get("name"), f.get("size")) for f in (d.get("files") or [])]
        print(f"[{label}] title={d.get('title','')[:80]} | lic={d.get('license',{}).get('name','') if isinstance(d.get('license'), dict) else ''} | files={files}")

# 3. Check GitHub repos trees
gh_repos = [
    "DLR-TS/railpos-onboardeu",
    "SeniorWeiland/Prediction_Car_Body_Vibrations_from_Axle_Box_Acceleration",
    "wasimahmadpk/strukton_project",
    "AminAI-eng/railway-vibration-events",
    "ETH-PBL/Railway-Precise-Localization",
    "XYouZheng/Train-Bogie-Fault-Dataset",
    "Deltares-research/erju",
]
for repo in gh_repos:
    info = curl_json(f"https://api.github.com/repos/{repo}")
    tree = curl_json(f"https://api.github.com/repos/{repo}/contents")
    names = [x.get("name") for x in tree] if isinstance(tree, list) else tree
    print(f"[GH {repo}] size_kb={info.get('size') if isinstance(info,dict) else '?'} | lic={(info.get('license') or {}).get('spdx_id') if isinstance(info,dict) else '?'} | root={names}")

def load_or_fetch_zenodo(rid: str) -> dict:
    p = META_DIR / f"{rid}.json"
    if not p.exists() or p.stat().st_size == 0:
        d = curl_json(f"https://zenodo.org/api/records/{rid}")
        if isinstance(d, dict) and "metadata" in d:
            p.write_text(json.dumps(d, indent=2), encoding="utf-8")
            return d
        return {}
    return json.loads(p.read_text(encoding="utf-8"))

# 4. Print full file list of 16980643 (OnboardEU catalogue) & download metadata + smallest file + 16368240 complete
d169 = load_or_fetch_zenodo("16980643")
print("\n[Zenodo 16980643 ALL FILES]:")
for f in d169.get("files", []):
    print(f"  {f.get('key'):25s} {f.get('size',0):12d} bytes | {f.get('checksum')}")

# Download non-h5 metadata + smallest .h5 (Y617_3285050.h5 ~14MB) + 16368240 all small files + onboardeu_001.h5 & georef.h5
onb_dir = BASE / "onboardeu_16980643"
for f in d169.get("files", []):
    k = f["key"]
    if not k.endswith(".h5") or k == "Y617_3285050.h5":
        ok = curl_download(f["links"]["self"], onb_dir / k)
        print(f"Downloaded 16980643/{k}: {ok}")

d163 = load_or_fetch_zenodo("16368240")
georef_dir = BASE / "onboardeu_georef_16368240"
for f in d163.get("files", []):
    k = f["key"]
    ok = curl_download(f["links"]["self"], georef_dir / k)
    print(f"Downloaded 16368240/{k}: {ok} ({f['size']} B)")

# Download small datasets 17607068 (65MB), 17091186 (72MB), 10209428 README+plot_data
for rid, sub in [("17607068", "zenodo_17607068"), ("17091186", "zenodo_17091186"), ("10209428", "zenodo_10209428")]:
    dj = load_or_fetch_zenodo(rid)
    for f in dj.get("files", []):
        if f["size"] < 100_000_000:
            ok = curl_download(f["links"]["self"], BASE / sub / f["key"])
            print(f"Downloaded {rid}/{f['key']}: {ok} ({f['size']} B)")
        else:
            print(f"Skipped large file for initial triage {rid}/{f['key']} ({f['size']} B)")
