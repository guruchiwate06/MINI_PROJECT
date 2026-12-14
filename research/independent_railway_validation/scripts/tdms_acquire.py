#!/usr/bin/env python3
"""Reusable, resumable, checksum-verified dataset acquisition engine for TDMS.

Supports:
- Resumable HTTP downloads via curl (-C -, exponential backoff)
- Controlled parallel transfers via ThreadPoolExecutor
- Disk-space preflight safeguard before downloading
- HTML error-page detection (rejects WAF/login HTML saved as binary/data)
- Expected byte-size, MD5, and SHA-256 verification
- Safe ZIP archive validation
- Strict sealed-data isolation (never opens HDF5 contents of sealed files)
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import time
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


TDMS_SUBDIRS = [
    "international/rail_vivid",
    "international/dr_train",
    "international/onboard_eu/exposed",
    "international/onboard_eu/sealed/corridor_linked",
    "international/onboard_eu/sealed/unexposed_prefixes",
    "international/onboard_eu_companion",
    "international/citef",
    "international/syaifudin",
    "international/additional",
    "india/onboard_vibration",
    "india/track_geometry",
    "india/structural_vibration",
    "india/defect_images",
    "india/laser_scans",
    "india/prototype_samples",
    "india/academic_experiments",
    "india/maharashtra_metro",
    "india/government_specifications",
    "india/research_documents",
    "restricted_leads",
    "metadata",
    "manifests",
    "checksums",
    "download_logs",
    "processed",
    "quarantine",
]


@dataclass
class DownloadJob:
    job_id: str
    dataset: str
    url: str
    dest_path: str
    expected_bytes: int = 0
    expected_md5: str = ""
    expected_sha256: str = ""
    user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    fallback_urls: tuple[str, ...] = ()
    sealed: bool = False
    verify_zip: bool = False


EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_TLS = None

try:
    import threading
    import requests as _requests
    from requests.adapters import HTTPAdapter as _HTTPAdapter
    _TLS = threading.local()
except ImportError:
    _requests = None
    _HTTPAdapter = None


def _get_http_session(user_agent: str):
    if _requests is None or _TLS is None:
        return None
    sess = getattr(_TLS, "sessions", {}).get(user_agent)
    if sess is None:
        sess = _requests.Session()
        adapter = _HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({"User-Agent": user_agent})
        if not hasattr(_TLS, "sessions"):
            _TLS.sessions = {}
        _TLS.sessions[user_agent] = sess
    return sess


def init_tdms_tree(root: Path) -> None:
    for rel in TDMS_SUBDIRS:
        (root / rel).mkdir(parents=True, exist_ok=True)


def compute_hashes(path: Path, chunk_bytes: int = 1 << 20) -> tuple[str, str]:
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_bytes):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def is_html_error_payload(path: Path) -> bool:
    """Detect HTML error/WAF/login pages masquerading as binary/CSV/PDF/ZIP files."""
    ext = path.suffix.lower()
    if ext in (".html", ".htm"):
        return False
    try:
        head = path.read_bytes()[:512].lstrip().lower()
    except OSError:
        return True
    if not head:
        return ext != ".txt"
    if ext == ".json" and head.startswith((b"{", b"[")):
        return False
    markers = (b"<!doctype html", b"<html", b"<head", b"<title>403", b"<title>404", b"access denied", b"cloudflare")
    return any(head.startswith(m) or (m in head[:256] and b"<html" in head[:256]) for m in markers)


def verify_zip_integrity(path: Path) -> tuple[bool, str]:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                return False, f"corrupt_zip_member:{bad}"
            return True, f"zip_ok:{len(zf.namelist())}_entries"
    except Exception as exc:
        return False, f"zip_error:{exc}"


def check_disk_space(target_dir: Path, required_bytes: int, safety_margin_bytes: int = 2 * 1024**3) -> tuple[bool, dict[str, int]]:
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    needed = required_bytes + safety_margin_bytes
    ok = usage.free >= needed
    return ok, {
        "total_bytes": int(usage.total),
        "used_bytes": int(usage.used),
        "free_bytes": int(usage.free),
        "required_bytes": int(required_bytes),
        "safety_margin_bytes": int(safety_margin_bytes),
        "deficit_bytes": max(0, int(needed - usage.free)),
    }


def _quarantine_file(src: Path, quarantine_dir: Path, reason: str) -> Path:
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = quarantine_dir / f"{ts}_{reason}_{src.name}"
    if src.exists():
        shutil.move(str(src), str(dst))
    return dst


def download_job(job: DownloadJob, tdms_root: Path, *, max_attempts: int = 8) -> dict[str, Any]:
    dest = Path(job.dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    quarantine_dir = tdms_root / "quarantine"
    now = dt.datetime.now(dt.timezone.utc).isoformat()

    allow_zero = job.expected_bytes == 0 and job.expected_sha256.lower() == EMPTY_SHA256

    # Reuse if already present and verified
    if dest.exists() and (dest.stat().st_size > 0 or allow_zero):
        sz = dest.stat().st_size
        if job.expected_bytes and sz != job.expected_bytes:
            pass
        elif allow_zero and sz == 0:
            return {
                "job_id": job.job_id,
                "dataset": job.dataset,
                "status": "cached_verified",
                "dest_path": str(dest),
                "bytes": 0,
                "md5": "d41d8cd98f00b204e9800998ecf8427e",
                "sha256": EMPTY_SHA256,
                "sealed": job.sealed,
                "note": "reused_verified_empty",
                "timestamp_utc": now,
            }
        elif not is_html_error_payload(dest):
            md5_hex, sha_hex = compute_hashes(dest)
            md5_ok = (not job.expected_md5) or (md5_hex.lower() == job.expected_md5.lower())
            sha_ok = (not job.expected_sha256) or (sha_hex.lower() == job.expected_sha256.lower())
            if md5_ok and sha_ok:
                zip_note = ""
                if job.verify_zip:
                    z_ok, z_msg = verify_zip_integrity(dest)
                    if not z_ok:
                        _quarantine_file(dest, quarantine_dir, "bad_zip")
                        zip_note = z_msg
                    else:
                        zip_note = z_msg
                if not zip_note.startswith(("corrupt_zip", "zip_error")):
                    return {
                        "job_id": job.job_id,
                        "dataset": job.dataset,
                        "status": "cached_verified",
                        "dest_path": str(dest),
                        "bytes": sz,
                        "md5": md5_hex,
                        "sha256": sha_hex,
                        "sealed": job.sealed,
                        "note": zip_note or "reused_verified",
                        "timestamp_utc": now,
                    }

    part = dest.with_name(dest.name + ".part")
    urls = [job.url, *job.fallback_urls]
    last_err = ""
    for attempt in range(max_attempts):
        url = urls[attempt % len(urls)]
        if part.exists() and job.expected_bytes and part.stat().st_size > job.expected_bytes:
            part.unlink(missing_ok=True)
        # Fast keep-alive HTTP pool for small files without existing partial payload
        use_pool = (_requests is not None) and (not part.exists()) and ((0 < job.expected_bytes <= 2 * 1024 * 1024) or allow_zero)
        rc = -1
        err_txt = ""
        if use_pool:
            try:
                sess = _get_http_session(job.user_agent)
                resp = sess.get(url, timeout=(15, 60), stream=False)
                if resp.status_code == 200:
                    part.write_bytes(resp.content)
                    rc = 0
                else:
                    rc = 22
                    err_txt = f"http_{resp.status_code}"
            except Exception as exc:
                rc = -1
                err_txt = str(exc)[:140]
        if not use_pool or rc not in (0, 22):
            cmd = [
                "curl.exe", "-4", "-f", "-L", "-C", "-",
                "--connect-timeout", "20", "--max-time", "1800",
                "--speed-limit", "2048", "--speed-time", "30",
                "-s", "-S", "-A", job.user_agent,
                "-o", str(part), url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            rc = res.returncode
            err_txt = (res.stderr or "").strip()
        if rc == 0 and part.exists() and (part.stat().st_size > 0 or allow_zero):
            sz = part.stat().st_size
            if sz == 0 and allow_zero:
                os.replace(part, dest)
                return {
                    "job_id": job.job_id,
                    "dataset": job.dataset,
                    "status": "downloaded_verified",
                    "dest_path": str(dest),
                    "bytes": 0,
                    "md5": "d41d8cd98f00b204e9800998ecf8427e",
                    "sha256": EMPTY_SHA256,
                    "sealed": job.sealed,
                    "note": f"attempt={attempt + 1}_empty",
                    "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                }
            if is_html_error_payload(part):
                _quarantine_file(part, quarantine_dir, "html_payload")
                last_err = "html_error_page_detected"
            elif job.expected_bytes and sz != job.expected_bytes:
                last_err = f"size_mismatch:{sz}!={job.expected_bytes}"
                if sz > job.expected_bytes:
                    part.unlink(missing_ok=True)
            else:
                md5_hex, sha_hex = compute_hashes(part)
                if job.expected_md5 and md5_hex.lower() != job.expected_md5.lower():
                    _quarantine_file(part, quarantine_dir, "md5_mismatch")
                    last_err = f"md5_mismatch:{md5_hex}!={job.expected_md5}"
                elif job.expected_sha256 and sha_hex.lower() != job.expected_sha256.lower():
                    _quarantine_file(part, quarantine_dir, "sha256_mismatch")
                    last_err = f"sha256_mismatch:{sha_hex}!={job.expected_sha256}"
                else:
                    if job.verify_zip:
                        z_ok, z_msg = verify_zip_integrity(part)
                        if not z_ok:
                            _quarantine_file(part, quarantine_dir, "corrupt_zip")
                            last_err = z_msg
                            time.sleep(min(16, 2 ** min(attempt, 4)))
                            continue
                    os.replace(part, dest)
                    return {
                        "job_id": job.job_id,
                        "dataset": job.dataset,
                        "status": "downloaded_verified",
                        "dest_path": str(dest),
                        "bytes": sz,
                        "md5": md5_hex,
                        "sha256": sha_hex,
                        "sealed": job.sealed,
                        "note": f"attempt={attempt + 1}",
                        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    }
        else:
            last_err = f"curl_rc={rc}:{err_txt[:140]}"
            if "403" in err_txt or "404" in err_txt or "401" in err_txt:
                if len(urls) == 1 or attempt >= len(urls) - 1:
                    break
            if "416" in err_txt:
                part.unlink(missing_ok=True)
        time.sleep(min(16, 1.5 * (2 ** min(attempt, 3))))

    return {
        "job_id": job.job_id,
        "dataset": job.dataset,
        "status": "failed",
        "dest_path": str(dest),
        "bytes": 0,
        "md5": "",
        "sha256": "",
        "sealed": job.sealed,
        "note": last_err,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def run_batch(
    jobs: list[DownloadJob],
    tdms_root: Path,
    *,
    max_workers: int = 4,
    log_path: Path | None = None,
) -> list[dict[str, Any]]:
    init_tdms_tree(tdms_root)
    pending_bytes = 0
    for j in jobs:
        p = Path(j.dest_path)
        if not (p.exists() and (not j.expected_bytes or p.stat().st_size == j.expected_bytes)):
            pending_bytes += j.expected_bytes
    ok, space_info = check_disk_space(tdms_root, pending_bytes)
    if not ok:
        raise RuntimeError(
            f"Insufficient disk space at {tdms_root}: need {space_info['required_bytes']:,} B + "
            f"{space_info['safety_margin_bytes']:,} B margin, free={space_info['free_bytes']:,} B, "
            f"deficit={space_info['deficit_bytes']:,} B"
        )

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(lambda j: download_job(j, tdms_root), jobs):
            results.append(res)
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(res) + "\n")
    return results
