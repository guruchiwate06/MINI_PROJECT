#!/usr/bin/env python3
"""Inspect all dataset/repo entries in relevant_rail_hits.json and run targeted DataCite/Mendeley/OpenAIRE searches."""
from __future__ import annotations
import json
import subprocess
import urllib.parse
from pathlib import Path

OUT_DIR = Path(r"E:\Mini-Project\data\external_discovery")
relevant = json.loads((OUT_DIR / "relevant_rail_hits.json").read_text(encoding="utf-8"))

print("=== NON-PDF / DATASET / REPO HITS FROM API SEARCH ===")
for r in relevant:
    # skip obvious 1800s/old papers or pdf-only articles unless dataset/repo
    yr = r.get("pub_date", "")[:4]
    if yr.isdigit() and int(yr) < 2010:
        continue
    fns = " ".join(r.get("file_names", [])).lower()
    src = r["source"]
    if src == "Zenodo" and r.get("resource_type") not in ("dataset", "software", "") and ".csv" not in fns and ".h5" not in fns and ".mat" not in fns and ".zip" not in fns:
        continue
    print(f"[{src}] ({r['pub_date'][:10]}) [{r.get('resource_type')}] {r['title'][:95]} | {r['doi'] or r['url']} | files={r['n_files']} ({round(r.get('total_bytes',0)/1e6,2)}MB) {r.get('file_names',[])[:4]}")

def curl_json(url: str, timeout: int = 15):
    cmd = ["curl.exe", "-4", "-s", "-L", "-m", str(timeout), "-H", "Accept: application/json", url]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout + 3)
    try:
        return json.loads(res.stdout)
    except Exception:
        return None

print("\n=== TARGETED DATACITE / MENDELEY / IEEE DATAPORT / 4TU / B2SHARE QUERIES ===")
dc_queries = [
    "railway AND acceleration",
    "axle box AND acceleration",
    "track irregularity AND vibration",
    "rail corrugation AND acceleration",
    "rail vehicle AND accelerometer",
    "railway turnout AND acceleration",
    "OnboardEU",
    "DR-Train",
]
seen = set()
dc_hits = []
for q in dc_queries:
    u = f"https://api.datacite.org/dois?query={urllib.parse.quote(q)}&resource-type-id=dataset&page[size]=30"
    d = curl_json(u)
    if isinstance(d, dict) and "data" in d:
        for item in d["data"]:
            doi = item.get("id", "")
            if doi in seen:
                continue
            seen.add(doi)
            attr = item.get("attributes", {})
            titles = attr.get("titles") or []
            title = titles[0].get("title", "") if titles else ""
            pub = attr.get("publisher", "")
            yr = attr.get("publicationYear", "")
            url = attr.get("url", "")
            descs = attr.get("descriptions") or []
            desc = descs[0].get("description", "")[:220] if descs and isinstance(descs[0], dict) else ""
            dc_hits.append({"doi": doi, "title": title, "publisher": pub, "year": yr, "url": url, "desc": desc})
            print(f"  [DataCite:{pub}] ({yr}) {title[:90]} | {doi} | {url}")

# Also search Zenodo specifically for DLR-TS, AIT, CITEF, Mendeley mirrors, "tram" dataset, "rail" csv/hdf5/mat
print("\n=== EXTRA ZENODO DATASET QUERIES ===")
for q in [
    "tram vibration", "rail joint vibration", "track recording",
    "DLR-TS rail", "railway condition monitoring", "metro vibration track",
    "Achslager", "Gleislage", "spoor", "voie ferree",
]:
    u = f"https://zenodo.org/api/records?q={urllib.parse.quote(q)}&type=dataset&size=15"
    d = curl_json(u)
    if isinstance(d, dict) and "hits" in d:
        for h in d["hits"].get("hits", []):
            rid = h["id"]
            if f"10.5281/zenodo.{rid}" in seen:
                continue
            seen.add(f"10.5281/zenodo.{rid}")
            m = h.get("metadata", {})
            files = [(f.get("key"), f.get("size")) for f in h.get("files", [])]
            mb = round(sum(s for _, s in files)/1e6, 2)
            print(f"  [ZenodoExtra] ({m.get('publication_date','')[:10]}) {m.get('title','')[:90]} | id={rid} | files={len(files)} ({mb}MB) {[k for k,_ in files[:4]]}")

(OUT_DIR / "datacite_hits.json").write_text(json.dumps(dc_hits, indent=2), encoding="utf-8")
