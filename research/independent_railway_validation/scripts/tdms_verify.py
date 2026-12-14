#!/usr/bin/env python3
"""Integrity verification & duplicate audit script for TDMS_DATA and local repositories.

Performs:
- Size + MD5/SHA-256 verification across downloaded assets without opening sealed HDF5 contents
- HTML error-page detection across all acquired files
- Duplicate file detection via SHA-256
- Generates portable manifests and checksum logs
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from tdms_acquire import compute_hashes, is_html_error_payload


def scan_tdms_root(tdms_root: Path) -> dict[str, Any]:
    files_info: list[dict[str, Any]] = []
    by_sha: dict[str, list[str]] = defaultdict(list)
    html_corrupt: list[str] = []
    total_bytes = 0

    for p in sorted(tdms_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(tdms_root).as_posix()
        if rel.startswith(("quarantine/", "download_logs/", "checksums/", "manifests/")):
            continue
        if p.suffix.lower() == ".part":
            continue
        sz = p.stat().st_size
        total_bytes += sz
        html_flag = is_html_error_payload(p)
        if html_flag:
            html_corrupt.append(rel)
        md5_hex, sha_hex = compute_hashes(p)
        by_sha[sha_hex].append(rel)
        sealed = "/sealed/" in f"/{rel}"
        files_info.append({
            "rel_path": rel,
            "bytes": sz,
            "md5": md5_hex,
            "sha256": sha_hex,
            "sealed": sealed,
            "html_error_suspect": html_flag,
        })

    duplicates = {k: v for k, v in by_sha.items() if len(v) > 1}
    return {
        "file_count": len(files_info),
        "total_bytes": total_bytes,
        "html_error_suspects": html_corrupt,
        "duplicate_sha256_groups": len(duplicates),
        "duplicates": duplicates,
        "files": files_info,
    }


def write_checksums(scan: dict[str, Any], out_sha: Path) -> None:
    out_sha.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{row['sha256']}  {row['rel_path']}" for row in scan["files"]]
    out_sha.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tdms-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-sha256", type=Path, default=None)
    args = parser.parse_args()

    scan = scan_tdms_root(args.tdms_root)
    if args.out_sha256:
        write_checksums(scan, args.out_sha256)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(scan, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {scan['file_count']} files ({scan['total_bytes']:,} B); html_suspects={len(scan['html_error_suspects'])}; dup_groups={scan['duplicate_sha256_groups']}")


if __name__ == "__main__":
    main()
