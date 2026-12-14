#!/usr/bin/env python3
"""
Global Open-Repository API Search (IPv4 curl.exe subprocess backend to prevent Windows urllib IPv6 stalls).
Queries Zenodo, Figshare, 4TU.ResearchData, Harvard Dataverse, Dryad, DataCite,
OpenAIRE, Hugging Face, and GitHub REST APIs in parallel and writes deduplicated results.
"""
from __future__ import annotations

import concurrent.futures
import json
import subprocess
import time
import urllib.parse
from pathlib import Path

OUT_DIR = Path(r"E:\Mini-Project\data\external_discovery")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "api_search_results.json"

def curl_json(url: str, post_payload: dict | None = None, timeout: int = 12) -> dict | list | None:
    cmd = ["curl.exe", "-4", "-s", "-L", "-m", str(timeout), "-H", "Accept: application/json", "-A", "RailVIVID-Audit/1.0"]
    if post_payload is not None:
        cmd.extend(["-X", "POST", "-H", "Content-Type: application/json", "-d", json.dumps(post_payload)])
    cmd.append(url)
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout + 3)
        if res.returncode != 0 or not res.stdout.strip():
            return {"_error": f"rc={res.returncode}", "_url": url}
        return json.loads(res.stdout)
    except Exception as exc:
        return {"_error": str(exc), "_url": url}

def search_zenodo(q: str) -> list[dict]:
    url = f"https://zenodo.org/api/records?q={urllib.parse.quote(q)}&size=25"
    res = curl_json(url)
    out = []
    if isinstance(res, dict) and "hits" in res and "hits" in res["hits"]:
        for h in res["hits"]["hits"]:
            rid = h.get("id")
            meta = h.get("metadata", {})
            files = h.get("files", [])
            total_size = sum(int(f.get("size", 0) or 0) for f in files)
            lic_obj = meta.get("license")
            lic = lic_obj.get("id", "") if isinstance(lic_obj, dict) else str(lic_obj or "")
            out.append({
                "source": "Zenodo",
                "query": q,
                "id": str(rid),
                "doi": h.get("doi") or meta.get("doi", ""),
                "url": h.get("links", {}).get("self_html", f"https://zenodo.org/records/{rid}"),
                "title": meta.get("title", ""),
                "resource_type": (meta.get("resource_type") or {}).get("type", ""),
                "pub_date": meta.get("publication_date", ""),
                "license": lic,
                "access_right": meta.get("access_right", ""),
                "creators": [c.get("name", "") for c in meta.get("creators", [])[:5]],
                "description": (meta.get("description") or "")[:400],
                "n_files": len(files),
                "total_bytes": total_size,
                "file_names": [f.get("key", "") for f in files[:10]],
            })
    return out

def search_figshare_like(source: str, endpoint: str, q: str) -> list[dict]:
    res = curl_json(endpoint, post_payload={"search_for": q, "page_size": 25})
    out = []
    if isinstance(res, list):
        for item in res:
            out.append({
                "source": source,
                "query": q,
                "id": str(item.get("id", "")),
                "doi": item.get("doi", ""),
                "url": item.get("url_public_html", ""),
                "title": item.get("title", ""),
                "resource_type": item.get("defined_type_name", ""),
                "pub_date": item.get("published_date", ""),
                "license": "",
                "access_right": "open",
                "creators": [],
                "description": "",
                "n_files": 0,
                "total_bytes": 0,
                "file_names": [],
            })
    return out

def search_dataverse(q: str) -> list[dict]:
    url = f"https://dataverse.harvard.edu/api/search?q={urllib.parse.quote(q)}&type=dataset&per_page=20"
    res = curl_json(url)
    out = []
    if isinstance(res, dict) and res.get("status") == "OK":
        for item in res.get("data", {}).get("items", []):
            out.append({
                "source": "Harvard Dataverse",
                "query": q,
                "id": item.get("global_id", ""),
                "doi": item.get("global_id", ""),
                "url": item.get("url", ""),
                "title": item.get("name", ""),
                "resource_type": "dataset",
                "pub_date": item.get("published_at", ""),
                "license": "",
                "access_right": "open",
                "creators": item.get("authors", [])[:5],
                "description": (item.get("description") or "")[:400],
                "n_files": 0,
                "total_bytes": 0,
                "file_names": [],
            })
    return out

def search_dryad(q: str) -> list[dict]:
    url = f"https://datadryad.org/api/v2/search?q={urllib.parse.quote(q)}&per_page=20"
    res = curl_json(url)
    out = []
    if isinstance(res, dict):
        for item in res.get("_embedded", {}).get("stash:datasets", []):
            out.append({
                "source": "Dryad",
                "query": q,
                "id": item.get("identifier", ""),
                "doi": item.get("identifier", ""),
                "url": f"https://doi.org/{item.get('identifier','').replace('doi:','')}",
                "title": item.get("title", ""),
                "resource_type": "dataset",
                "pub_date": item.get("publicationDate", ""),
                "license": item.get("license", ""),
                "access_right": "open",
                "creators": [f"{a.get('firstName','')} {a.get('lastName','')}".strip() for a in item.get("authors", [])[:5]],
                "description": (item.get("abstract") or "")[:400],
                "n_files": 0,
                "total_bytes": int(item.get("storageSize", 0) or 0),
                "file_names": [],
            })
    return out

def search_datacite(q: str) -> list[dict]:
    url = f"https://api.datacite.org/dois?query={urllib.parse.quote(q)}&resource-type-id=dataset&page[size]=25"
    res = curl_json(url)
    out = []
    if isinstance(res, dict) and "data" in res:
        for item in res["data"]:
            attr = item.get("attributes", {})
            descs = attr.get("descriptions") or []
            desc = descs[0].get("description", "") if descs and isinstance(descs[0], dict) else ""
            titles = attr.get("titles") or []
            title = titles[0].get("title", "") if titles and isinstance(titles[0], dict) else ""
            rights = attr.get("rightsList") or []
            lic = (rights[0].get("rightsIdentifier", "") or rights[0].get("rights", "")) if rights and isinstance(rights[0], dict) else ""
            out.append({
                "source": f"DataCite/{attr.get('publisher','')}",
                "query": q,
                "id": item.get("id", ""),
                "doi": attr.get("doi", ""),
                "url": attr.get("url", ""),
                "title": title,
                "resource_type": "dataset",
                "pub_date": str(attr.get("publicationYear", "")),
                "license": lic,
                "access_right": "open",
                "creators": [c.get("name", "") for c in (attr.get("creators") or [])[:5]],
                "description": desc[:400],
                "n_files": 0,
                "total_bytes": 0,
                "file_names": [],
            })
    return out

def search_huggingface(q: str) -> list[dict]:
    url = f"https://huggingface.co/api/datasets?search={urllib.parse.quote(q)}&limit=25"
    res = curl_json(url)
    out = []
    if isinstance(res, list):
        for item in res:
            out.append({
                "source": "HuggingFace",
                "query": q,
                "id": item.get("id", ""),
                "doi": "",
                "url": f"https://huggingface.co/datasets/{item.get('id','')}",
                "title": item.get("id", ""),
                "resource_type": "dataset",
                "pub_date": item.get("createdAt", ""),
                "license": "",
                "access_right": "gated" if item.get("gated") else "open",
                "creators": [item.get("author", "")],
                "description": (item.get("description") or "")[:400],
                "n_files": 0,
                "total_bytes": 0,
                "file_names": [],
            })
    return out

def search_github(q: str) -> list[dict]:
    url = f"https://api.github.com/search/repositories?q={urllib.parse.quote(q)}&per_page=20&sort=stars"
    res = curl_json(url)
    out = []
    if isinstance(res, dict) and "items" in res:
        for item in res["items"]:
            lic = (item.get("license") or {}).get("spdx_id", "") if isinstance(item.get("license"), dict) else ""
            out.append({
                "source": "GitHub",
                "query": q,
                "id": item.get("full_name", ""),
                "doi": "",
                "url": item.get("html_url", ""),
                "title": item.get("full_name", ""),
                "resource_type": "repo",
                "pub_date": item.get("updated_at", ""),
                "license": lic,
                "access_right": "open",
                "creators": [item.get("owner", {}).get("login", "")],
                "description": (item.get("description") or "")[:400],
                "n_files": 0,
                "total_bytes": int(item.get("size", 0) or 0) * 1024,
                "file_names": [],
            })
    return out

def main() -> None:
    t0 = time.time()
    tasks = []
    queries_zenodo = [
        "axle box acceleration", "axle-box acceleration", "railway track acceleration",
        "railway bogie acceleration", "rail corrugation acceleration", "insulated rail joint",
        "rail squat", "turnout acceleration", "tram acceleration track",
        "light rail acceleration", "track irregularity acceleration", "track geometry acceleration",
        "Achslagerbeschleunigung", "OnboardEU", "DR-Train", "HavenZuG", "wheel-rail impact",
        "railway track vibration dataset",
    ]
    for q in queries_zenodo:
        tasks.append(("zenodo", q))

    other_q = [
        "axle box acceleration", "railway track vibration acceleration",
        "rail corrugation", "railway turnout acceleration", "tram acceleration track",
        "rail joint acceleration", "track irregularity railway", "railway vibration dataset",
    ]
    for q in other_q:
        tasks.append(("figshare", q))
        tasks.append(("4tu", q))
        tasks.append(("dataverse", q))
        tasks.append(("dryad", q))
        tasks.append(("datacite", q))

    for q in ["railway vibration", "axle box acceleration", "rail track defect", "railway track monitoring", "railroad acceleration"]:
        tasks.append(("huggingface", q))
        tasks.append(("github", q))

    def run_task(kind: str, q: str) -> list[dict]:
        if kind == "zenodo":
            return search_zenodo(q)
        if kind == "figshare":
            return search_figshare_like("Figshare", "https://api.figshare.com/v2/articles/search", q)
        if kind == "4tu":
            return search_figshare_like("4TU.ResearchData", "https://data.4tu.nl/v2/articles/search", q)
        if kind == "dataverse":
            return search_dataverse(q)
        if kind == "dryad":
            return search_dryad(q)
        if kind == "datacite":
            return search_datacite(q)
        if kind == "huggingface":
            return search_huggingface(q)
        if kind == "github":
            return search_github(q)
        return []

    all_records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(run_task, k, q): (k, q) for k, q in tasks}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            all_records.extend(res)
            if i % 15 == 0 or i == len(tasks):
                print(f"Progress {i}/{len(tasks)} tasks, {len(all_records)} hits", flush=True)

    dedup = {}
    for rec in all_records:
        key = (rec["source"], rec["doi"] or rec["url"] or rec["id"])
        if key not in dedup:
            dedup[key] = rec
        elif rec["query"] not in dedup[key]["query"]:
            dedup[key]["query"] += " | " + rec["query"]

    records = list(dedup.values())
    OUT_JSON.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 2),
        "raw_hits": len(all_records),
        "dedup_hits": len(records),
        "records": records,
    }, indent=2), encoding="utf-8")
    print(f"Done in {time.time()-t0:.2f}s: {len(all_records)} raw hits -> {len(records)} unique records", flush=True)

if __name__ == "__main__":
    main()
