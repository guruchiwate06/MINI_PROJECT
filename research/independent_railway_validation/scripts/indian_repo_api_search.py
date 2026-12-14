#!/usr/bin/env python3
"""
Dedicated programmatic API search across Zenodo, Figshare, GitHub, Harvard Dataverse,
and OpenAlex (Indian institutions + railway vibration / track geometry / TRC / OMS / ITMS)
to discover all downloadable Indian railway measurement datasets & supplementary archives.
Uses IPv4 curl.exe subprocess for clean Windows TLS/IPv4 reliability.
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.parse
from pathlib import Path

OUT_DIR = Path(r"E:\Mini-Project\data\external_discovery\indian_railways")
OUT_JSON = OUT_DIR / "indian_api_search_results.json"


def curl_json(url: str, headers: list[str] | None = None, timeout: int = 25) -> dict | list | None:
    cmd = ["curl.exe", "-4", "-s", "-L", "--connect-timeout", "10", "--max-time", str(timeout), "-A", "RailVIVID-IndiaSearch/1.0"]
    for h in (headers or []):
        cmd.extend(["-H", h])
    cmd.append(url)
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not res.stdout.strip():
        return None
    try:
        return json.loads(res.stdout)
    except Exception:
        return None


def search_zenodo() -> list[dict]:
    queries = [
        "Indian Railways",
        "RDSO railway",
        "IRICEN track",
        "IIT Madras railway",
        "IIT Kanpur railway",
        "IIT Bombay railway",
        "IIT Roorkee railway",
        "IIT Kharagpur railway",
        "CSIO oscillation railway",
        "Ponneri railway bridge",
        "Integrated Track Monitoring System railway",
        "Track Recording Car railway",
        "Oscillation Monitoring System railway",
        "Indigenous Integrated Track Monitoring System",
        "North Western Railway track",
        "Mumbai Metro track",
        "Pune Metro track",
    ]
    hits = []
    for q in queries:
        u = "https://zenodo.org/api/records?" + urllib.parse.urlencode({"q": q, "size": 20})
        data = curl_json(u)
        if not isinstance(data, dict):
            continue
        for r in data.get("hits", {}).get("hits", []):
            md = r.get("metadata", {})
            files = r.get("files", [])
            hits.append({
                "source": "Zenodo",
                "query": q,
                "id": str(r.get("id")),
                "doi": r.get("doi", ""),
                "url": r.get("links", {}).get("self_html", ""),
                "title": md.get("title", ""),
                "pub_date": md.get("publication_date", ""),
                "resource_type": md.get("resource_type", {}).get("type", ""),
                "access_right": md.get("access_right", ""),
                "license": (md.get("license") or {}).get("id", ""),
                "creators": [f"{c.get('name','')} ({c.get('affiliation','')})" for c in md.get("creators", [])[:6]],
                "description": (md.get("description") or "")[:600],
                "n_files": len(files),
                "total_bytes": sum(int(f.get("size", 0)) for f in files),
                "file_names": [f.get("key") for f in files[:25]],
            })
        time.sleep(0.2)
    return hits


def search_figshare() -> list[dict]:
    queries = [
        "Indian Railways vibration",
        "Indian railway track geometry",
        "IIT Madras railway",
        "IIT Kanpur railway",
        "IIT Roorkee railway",
        "RDSO railway",
        "Ponneri bridge",
        "oscillation monitoring railway",
    ]
    hits = []
    for q in queries:
        body = json.dumps({"search_for": q, "page_size": 20})
        cmd = [
            "curl.exe", "-4", "-s", "-L", "--max-time", "20",
            "-X", "POST", "-H", "Content-Type: application/json",
            "-d", body, "https://api.figshare.com/v2/articles/search",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            continue
        try:
            arr = json.loads(res.stdout)
        except Exception:
            continue
        if isinstance(arr, list):
            for r in arr:
                hits.append({
                    "source": "Figshare",
                    "query": q,
                    "id": str(r.get("id")),
                    "doi": r.get("doi", ""),
                    "url": r.get("url_public_html", ""),
                    "title": r.get("title", ""),
                    "pub_date": r.get("published_date", ""),
                    "resource_type": r.get("defined_type_name", ""),
                    "access_right": "open",
                    "license": "",
                    "creators": [],
                    "description": "",
                    "n_files": 0,
                    "total_bytes": 0,
                    "file_names": [],
                })
        time.sleep(0.2)
    return hits


def search_github() -> list[dict]:
    queries = [
        "indian railway vibration OR accelerometer OR track geometry",
        "rdso railway OR iricen OR oscillation monitoring",
        "itms railway OR track recording car india",
        "ponneri railway OR iit madras railway OR iit kanpur railway",
        "rail defect india dataset",
    ]
    hits = []
    for q in queries:
        u = "https://api.github.com/search/repositories?" + urllib.parse.urlencode({"q": q, "per_page": 20})
        data = curl_json(u, headers=["Accept: application/vnd.github+json"])
        if not isinstance(data, dict):
            continue
        for r in data.get("items", []):
            hits.append({
                "source": "GitHub",
                "query": q,
                "id": r.get("full_name", ""),
                "doi": "",
                "url": r.get("html_url", ""),
                "title": r.get("full_name", "") + " - " + (r.get("description") or ""),
                "pub_date": (r.get("updated_at") or "")[:10],
                "resource_type": "software/repo",
                "access_right": "open",
                "license": (r.get("license") or {}).get("spdx_id", ""),
                "creators": [r.get("owner", {}).get("login", "")],
                "description": r.get("description") or "",
                "n_files": 0,
                "total_bytes": int(r.get("size", 0)) * 1024,
                "file_names": [],
            })
        time.sleep(0.5)
    return hits


def search_openalex_india_papers() -> list[dict]:
    """Find Indian railway vibration / TRC / ITMS / geometry peer-reviewed papers with DOI & supplementary data clues."""
    queries = [
        "Indian Railways track recording car OR ITMS OR oscillation monitoring",
        "India axle box acceleration OR track geometry irregularity railway",
        "IIT Kanpur OR IIT Madras OR IIT Bombay OR IIT Roorkee railway track vibration",
        "CSIR CSIO oscillation monitoring railway",
    ]
    hits = []
    for q in queries:
        u = "https://api.openalex.org/works?" + urllib.parse.urlencode({"search": q, "filter": "authorships.countries:in", "per-page": 25})
        data = curl_json(u)
        if not isinstance(data, dict):
            continue
        for w in data.get("results", []):
            insts = sorted({inst.get("display_name", "") for a in w.get("authorships", []) for inst in a.get("institutions", []) if inst.get("display_name")})
            hits.append({
                "source": "OpenAlex_IN",
                "query": q,
                "id": w.get("id", ""),
                "doi": w.get("doi", ""),
                "url": (w.get("primary_location") or {}).get("landing_page_url") or w.get("doi", ""),
                "title": w.get("title", ""),
                "pub_date": str(w.get("publication_year", "")),
                "resource_type": w.get("type", ""),
                "access_right": "oa" if (w.get("open_access") or {}).get("is_oa") else "closed",
                "license": "",
                "creators": insts[:6],
                "description": f"is_oa={(w.get('open_access') or {}).get('is_oa')}; oa_url={(w.get('open_access') or {}).get('oa_url')}; cited_by={w.get('cited_by_count')}",
                "n_files": 0,
                "total_bytes": 0,
                "file_names": [],
            })
        time.sleep(0.2)
    return hits


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_hits = search_zenodo() + search_figshare() + search_github() + search_openalex_india_papers()
    # Deduplicate by (source, id)
    seen = set()
    uniq = []
    for h in all_hits:
        k = (h["source"], h["id"])
        if k not in seen:
            seen.add(k)
            uniq.append(h)
    OUT_JSON.write_text(json.dumps({"raw_count": len(all_hits), "unique_count": len(uniq), "hits": uniq}, indent=2), encoding="utf-8")
    by_src = {}
    for h in uniq:
        by_src[h["source"]] = by_src.get(h["source"], 0) + 1
    print(f"Indian search complete: {len(all_hits)} raw -> {len(uniq)} unique hits: {by_src}")


if __name__ == "__main__":
    main()
