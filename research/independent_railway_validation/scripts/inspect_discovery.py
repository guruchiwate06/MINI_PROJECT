#!/usr/bin/env python3
"""Summarize downloaded Zenodo manifests and rank/inspect api_search_results.json."""
from __future__ import annotations
import glob
import json
from pathlib import Path

print("=== KEY ZENODO METADATA MANIFESTS ===")
for p in sorted(glob.glob(r"E:\Mini-Project\data\external_discovery\zenodo_meta\*.json")):
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        print(f"{p}: read error {e}")
        continue
    m = d.get("metadata", {})
    files = [(f.get("key"), f.get("size")) for f in d.get("files", [])]
    lic = m.get("license", {}).get("id") if isinstance(m.get("license"), dict) else m.get("license")
    print(f"--- {Path(p).stem} | DOI={d.get('doi')} | lic={lic} | right={m.get('access_right')} ---")
    print("  Title:", m.get("title"))
    print("  Files:", len(files), "| Total MB:", round(sum(s for _, s in files)/1e6, 2))
    print("  Sample files:", files[:10])
    rel = m.get("related_identifiers", [])
    if rel:
        print("  Related:", rel[:5])

res_path = Path(r"E:\Mini-Project\data\external_discovery\api_search_results.json")
if res_path.exists():
    data = json.load(open(res_path, encoding="utf-8"))
    recs = data["records"]
    print(f"\n=== API SEARCH RESULTS ({data['dedup_hits']} unique from {data['raw_hits']} raw in {data['elapsed_s']}s) ===")
    by_src = {}
    for r in recs:
        s = r["source"].split("/")[0]
        by_src[s] = by_src.get(s, 0) + 1
    print("Counts by repo:", by_src)

    # Filter specifically railway/tram/train/track + sensor/acceleration/geometry/defect
    rail_kw = ("rail", "train", "tram", "track", "bogie", "axle", "wheel", "turnout", "switch", "crossing", "corrugation", "squat", "onboardeu", "citef", "dr-train", "havenzug", "schiene", "gleis", "achslager")
    relevant = []
    for r in recs:
        blob = (r.get("title", "") + " " + r.get("description", "") + " " + " ".join(r.get("file_names", []))).lower()
        if any(k in blob for k in rail_kw):
            relevant.append(r)
    print(f"Rail-domain relevant records: {len(relevant)}")
    out_rel = res_path.parent / "relevant_rail_hits.json"
    out_rel.write_text(json.dumps(relevant, indent=2), encoding="utf-8")
    for r in relevant[:80]:
        mb = round(r.get("total_bytes", 0) / 1e6, 2)
        print(f"  [{r['source']}] ({r['pub_date'][:10]}) {r['title'][:90]} | DOI/URL={r['doi'] or r['url']} | lic={r['license']} | files={r['n_files']} ({mb} MB)")
