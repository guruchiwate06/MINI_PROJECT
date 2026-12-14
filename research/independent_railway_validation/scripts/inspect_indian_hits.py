#!/usr/bin/env python3
"""Filter and inspect all 341 Indian railway API hits across Zenodo, Figshare, GitHub, and OpenAlex_IN."""
from __future__ import annotations
import json
from pathlib import Path

SRC = Path(r"E:\Mini-Project\data\external_discovery\indian_railways\indian_api_search_results.json")
OUT = Path(r"E:\Mini-Project\code\worktrees\MINI_PROJECT_indep_val\research\independent_railway_validation\evidence\indian_search_screened.json")

RAIL_TERMS = ("rail", "track", "train", "locomotive", "bogie", "axle", "metro", "rdso", "iricen", "csio", "ponneri", "corrugat", "geometry", "vibration", "oscillation", "sperling")

def main() -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    hits = d["hits"]
    rel_zenodo = []
    for h in hits:
        txt = (str(h.get("title", "")) + " " + str(h.get("description", ""))).lower()
        src = h["source"]
        if src == "Zenodo":
            has_rail = any(w in txt for w in ("rail", "track", "train", "bogie", "axle", "metro", "rdso", "iricen", "oscillation", "sperling"))
            has_vib_or_data = h.get("total_bytes", 0) > 0 and any(w in txt for w in ("vibration", "accel", "geometry", "track", "rdso", "india", "metro", "bogie", "bridge", "corrugat", "defect"))
            if has_rail and (has_vib_or_data or "india" in txt or "iit" in txt or "ponneri" in txt or "20080275" in str(h.get("id"))):
                rel_zenodo.append({k: h[k] for k in ("id", "title", "resource_type", "pub_date", "total_bytes", "file_names", "url", "creators")})
    fig_gh = [h for h in hits if h["source"] in ("Figshare", "GitHub")]
    oa_in = [h for h in hits if h["source"] == "OpenAlex_IN"]
    out = {
        "n_relevant_zenodo": len(rel_zenodo),
        "relevant_zenodo": rel_zenodo[:40],
        "figshare_and_github": fig_gh,
        "openalex_india_papers": oa_in,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Relevant Zenodo: {len(rel_zenodo)} | Figshare+GH: {len(fig_gh)} | OpenAlex_IN: {len(oa_in)}")
    for z in rel_zenodo:
        print(f"  [Z {z['id']}] {z['total_bytes']}B | {z['resource_type']} | {z['title'][:80]} | files={z['file_names'][:5]}")
    for g in fig_gh:
        print(f"  [{g['source']} {g['id']}] {g['title'][:90]}")

if __name__ == "__main__":
    main()
