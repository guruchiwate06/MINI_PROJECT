#!/usr/bin/env python3
"""Orchestrates verified dataset acquisition and organization into TDMS_DATA."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from tdms_acquire import DownloadJob, check_disk_space, compute_hashes, init_tdms_tree, is_html_error_payload, run_batch

EXPOSED_ONBOARDEU = {
    "Y617_3285050.h5",
    "Y27_1545050.h5",
    "Y457_545050.h5",
    "X1666_175050.h5",
    "Y1066_1475050.h5",
    "Y1066_1625050.h5",
    "Y1066_1765050.h5",
    "Y43_15050.h5",
    "Y596_4325050.h5",
    "Y42_235050.h5",
}
CORRIDOR_LINKED_PREFIXES = ("Y27_", "Y596_")


def _curl_json(url: str) -> dict[str, Any]:
    res = subprocess.run(
        ["curl.exe", "-4", "-s", "-L", "--max-time", "25", "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", url],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return json.loads(res.stdout)


def stage_reused_small_metadata(tdms_root: Path, legacy_ext: Path) -> list[dict[str, Any]]:
    """Copy small metadata/companion/reference docs from legacy external_discovery into TDMS_DATA."""
    staged: list[dict[str, Any]] = []
    copies: list[tuple[Path, Path]] = []

    eu_src = legacy_ext / "onboardeu_16980643"
    for name in ("dataset_overview.csv", "general_metadata.toml", "license.txt", "README.md"):
        if (eu_src / name).exists():
            copies.append((eu_src / name, tdms_root / "international" / "onboard_eu" / name))
    pdf_eu = legacy_ext / "OnboardEU_Schlussbericht_v1.0.pdf"
    if pdf_eu.exists():
        copies.append((pdf_eu, tdms_root / "international" / "onboard_eu" / pdf_eu.name))

    comp_src = legacy_ext / "onboardeu_georef_16368240"
    if comp_src.exists():
        for p in comp_src.iterdir():
            if p.is_file():
                copies.append((p, tdms_root / "international" / "onboard_eu_companion" / p.name))

    ind_src = legacy_ext / "indian_railways"
    if (ind_src / "docs").exists():
        for p in (ind_src / "docs").iterdir():
            if p.is_file():
                copies.append((p, tdms_root / "india" / "government_specifications" / p.name))
    for name in ("frontiers_ponneri.pdf", "tum_kumawat_iitk_2021.pdf", "lhb_coach_nitish_2023.pdf"):
        if (ind_src / name).exists():
            copies.append((ind_src / name, tdms_root / "india" / "research_documents" / name))
    if (ind_src / "zenodo_20080275_Indigenous_ITMS.pdf").exists():
        copies.append((ind_src / "zenodo_20080275_Indigenous_ITMS.pdf", tdms_root / "india" / "prototype_samples" / "zenodo_20080275_Indigenous_ITMS.pdf"))
    for name in ("gh_tanish_sample_track.csv", "gh_tanish_README.md", "gh_tanish_SYSTEM_DESIGN.md", "gh_sneha_cropped_points.csv", "gh_sneha_README.md", "gh_karthik_README.md"):
        if (ind_src / name).exists():
            sub = "laser_scans" if "cropped_points" in name else "prototype_samples"
            copies.append((ind_src / name, tdms_root / "india" / sub / name))

    for meta_p in (legacy_ext / "zenodo_meta").glob("*.json"):
        copies.append((meta_p, tdms_root / "metadata" / "zenodo_meta" / meta_p.name))

    for src, dst in copies:
        if is_html_error_payload(src):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        md5_h, sha_h = compute_hashes(dst)
        staged.append({"src": str(src), "dst": str(dst.relative_to(tdms_root).as_posix()), "bytes": dst.stat().st_size, "md5": md5_h, "sha256": sha_h})
    return staged


def build_jobs(tdms_root: Path, legacy_ext: Path, phase: str) -> list[DownloadJob]:
    jobs: list[DownloadJob] = []

    if phase in ("core_intl", "all"):
        # 1. OnboardEU 16980643 remaining 15 sealed .h5 files
        eu_meta = json.loads((legacy_ext / "zenodo_meta" / "16980643.json").read_text(encoding="utf-8"))
        for f in eu_meta["files"]:
            key = f["key"]
            if not key.endswith(".h5") or key in EXPOSED_ONBOARDEU:
                continue
            bucket = "corridor_linked" if key.startswith(CORRIDOR_LINKED_PREFIXES) else "unexposed_prefixes"
            dest = tdms_root / "international" / "onboard_eu" / "sealed" / bucket / key
            md5_exp = (f.get("checksum") or "").replace("md5:", "")
            jobs.append(DownloadJob(
                job_id=f"onboardeu_{key}",
                dataset="OnboardEU_16980643_Sealed",
                url=f"https://zenodo.org/records/16980643/files/{key}?download=1",
                fallback_urls=(f"https://zenodo.org/api/records/16980643/files/{key}/content",),
                dest_path=str(dest),
                expected_bytes=int(f["size"]),
                expected_md5=md5_exp,
                user_agent="RailVIVID-IndepVal/1.0",
                sealed=True,
            ))

        # 2. CITEF README.pdf
        citef_meta = json.loads((legacy_ext / "zenodo_meta" / "16569018.json").read_text(encoding="utf-8"))
        for f in citef_meta["files"]:
            if f["key"] == "README.pdf":
                jobs.append(DownloadJob(
                    job_id="citef_readme_pdf",
                    dataset="CITEF_16569018",
                    url="https://zenodo.org/records/16569018/files/README.pdf?download=1",
                    dest_path=str(tdms_root / "international" / "citef" / "README.pdf"),
                    expected_bytes=int(f["size"]),
                    expected_md5=(f.get("checksum") or "").replace("md5:", ""),
                    user_agent="RailVIVID-IndepVal/1.0",
                ))

        # 3. Figshare 24973911 ("The vibration sensor on railway lines", CC BY 4.0) + 33353292/33353289 + Zenodo 1440978 + GitHub strukton
        fs24 = _curl_json("https://api.figshare.com/v2/articles/24973911")
        for f in fs24.get("files", []):
            jobs.append(DownloadJob(
                job_id=f"fs24973911_{f['name']}",
                dataset="Figshare_24973911",
                url=f["download_url"],
                dest_path=str(tdms_root / "international" / "additional" / "figshare_24973911" / f["name"]),
                expected_bytes=int(f["size"]),
                expected_md5=f.get("computed_md5", ""),
            ))
        for fid in ("33353292", "33353289"):
            fsd = _curl_json(f"https://api.figshare.com/v2/articles/{fid}")
            for f in fsd.get("files", []):
                jobs.append(DownloadJob(
                    job_id=f"fs{fid}_{f['name']}",
                    dataset=f"Figshare_{fid}",
                    url=f["download_url"],
                    dest_path=str(tdms_root / "international" / "additional" / f"figshare_{fid}" / f["name"]),
                    expected_bytes=int(f["size"]),
                    expected_md5=f.get("computed_md5", ""),
                ))
        jobs.append(DownloadJob(
            job_id="zenodo_1440978_netirail_aba",
            dataset="Restricted_NeTIRail_ABA_Paper",
            url="https://zenodo.org/records/1440978/files/Contribution_10296_fullpaper.pdf?download=1",
            dest_path=str(tdms_root / "restricted_leads" / "NeTIRail_INFRA_ABA_Contribution_10296.pdf"),
            expected_bytes=1488210,
            expected_md5="92a79eb7efabf4601563ef192ee1737b",
            user_agent="RailVIVID-IndepVal/1.0",
        ))
        jobs.append(DownloadJob(
            job_id="gh_strukton_project",
            dataset="ProRail_Strukton_RefCode",
            url="https://github.com/wasimahmadpk/strukton_project/archive/refs/heads/master.zip",
            dest_path=str(tdms_root / "restricted_leads" / "strukton_project_master.zip"),
            verify_zip=True,
        ))

    if phase in ("syaifudin", "all"):
        sy_meta = json.loads((legacy_ext / "mendeley_jc2rszd2vj.json").read_text(encoding="utf-8"))
        # Map unique filenames (some filenames repeat across Strain/Vibration/Noise folders; disambiguate using folder_id prefix)
        seen_names: dict[str, int] = {}
        for f in sy_meta.get("files", []):
            fn = f["filename"]
            if fn.startswith("~$"):
                continue  # Office lock file (165 B)
            cd = f["content_details"]
            seen_names[fn] = seen_names.get(fn, 0) + 1
            out_name = fn if seen_names[fn] == 1 else f"{f['folder_id'][:8]}_{fn}"
            jobs.append(DownloadJob(
                job_id=f"syaifudin_{f['id'][:8]}_{out_name}",
                dataset="Syaifudin_jc2rszd2vj_v4",
                url=cd["download_url"],
                dest_path=str(tdms_root / "international" / "syaifudin" / out_name),
                expected_bytes=int(f["size"]),
                expected_sha256=cd.get("sha256_hash", ""),
            ))

    if phase in ("india_core", "all"):
        nwr_meta = json.loads((legacy_ext / "indian_railways" / "mendeley_nwr_88sh5y3tmj.json").read_text(encoding="utf-8"))
        for f in nwr_meta["files"]:
            cd = f["content_details"]
            jobs.append(DownloadJob(
                job_id="nwr_88sh5y3tmj_v2_zip",
                dataset="NWR_Defect_Images_88sh5y3tmj_v2",
                url=cd["download_url"],
                dest_path=str(tdms_root / "india" / "defect_images" / "nwr_88sh5y3tmj_v2" / f["filename"]),
                expected_bytes=int(f["size"]),
                expected_sha256=cd.get("sha256_hash", ""),
                verify_zip=True,
            ))

        pon_meta = json.loads((legacy_ext / "indian_railways" / "mendeley_ponneri_hh52mhtndg.json").read_text(encoding="utf-8"))
        for f in pon_meta["files"]:
            cd = f["content_details"]
            jobs.append(DownloadJob(
                job_id="ponneri_hh52mhtndg_v2_xlsx",
                dataset="IITM_Ponneri_Bridge_hh52mhtndg_v2",
                url=cd["download_url"],
                dest_path=str(tdms_root / "india" / "structural_vibration" / "iitm_ponneri" / f["filename"]),
                expected_bytes=int(f["size"]),
                expected_sha256=cd.get("sha256_hash", ""),
            ))

        # Indian GitHub prototype repositories
        gh_protos = [
            ("gh_tanish2win_itms", "https://github.com/Tanish2win/Indigenous-Integrated-Track-Monitoring-System-ITMS-/archive/refs/heads/main.zip", "Tanish2win_ITMS_main.zip"),
            ("gh_snehanaik_sih2025", "https://github.com/Snehanaik-754/Indigenous-Integrated-Track-Monitoring-System-SIH2025-/archive/refs/heads/main.zip", "Snehanaik754_ITMS_SIH2025_main.zip"),
            ("gh_karthik_trolley", "https://github.com/Karthikeyaburra/railway-track-geometry-trolley/archive/refs/heads/main.zip", "karthikeyaburra_railway_track_geometry_trolley.zip"),
        ]
        for jid, u, out_n in gh_protos:
            jobs.append(DownloadJob(
                job_id=jid,
                dataset="Indian_GitHub_Prototypes",
                url=u,
                fallback_urls=(u.replace("/main.zip", "/master.zip"),),
                dest_path=str(tdms_root / "india" / "prototype_samples" / out_n),
                verify_zip=True,
            ))

    if phase in ("india_crack_9ht2zvs795", "all_with_crack"):
        meta_p = tdms_root / "metadata" / "mendeley_9ht2zvs795.json"
        if meta_p.exists():
            d9 = json.loads(meta_p.read_text(encoding="utf-8"))
        else:
            d9 = _curl_json("https://data.mendeley.com/public-api/datasets/9ht2zvs795")
            meta_p.write_text(json.dumps(d9, indent=2), encoding="utf-8")
        seen_c9: dict[str, int] = {}
        for f in d9.get("files", []):
            cd = f["content_details"]
            fn = f["filename"]
            seen_c9[fn] = seen_c9.get(fn, 0) + 1
            out_name = fn if seen_c9[fn] == 1 else f"{f['id'][:8]}_{fn}"
            jobs.append(DownloadJob(
                job_id=f"crack9ht_{f['id'][:8]}",
                dataset="Mendeley_Railway_Crack_9ht2zvs795_v1",
                url=cd["download_url"],
                dest_path=str(tdms_root / "india" / "defect_images" / "railway_crack_9ht2zvs795_v1" / out_name),
                expected_bytes=int(f["size"]),
                expected_sha256=cd.get("sha256_hash", ""),
            ))

    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tdms-root", type=Path, required=True)
    parser.add_argument("--legacy-ext-root", type=Path, required=True)
    parser.add_argument("--phase", choices=["stage_only", "core_intl", "syaifudin", "india_core", "india_crack_9ht2zvs795"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    init_tdms_tree(args.tdms_root)
    if args.phase == "stage_only":
        staged = stage_reused_small_metadata(args.tdms_root, args.legacy_ext_root)
        print(f"Staged {len(staged)} reused metadata/doc/companion files into {args.tdms_root}")
        return

    jobs = build_jobs(args.tdms_root, args.legacy_ext_root, args.phase)
    tot_pending = sum(j.expected_bytes for j in jobs if not (Path(j.dest_path).exists() and (not j.expected_bytes or Path(j.dest_path).stat().st_size == j.expected_bytes)))
    ok, sp = check_disk_space(args.tdms_root, tot_pending)
    print(f"Phase [{args.phase}]: {len(jobs)} jobs | pending={tot_pending:,} B ({tot_pending/(1024**3):.3f} GiB) | free={sp['free_bytes']/(1024**3):.2f} GiB | space_ok={ok}", flush=True)
    log_file = args.tdms_root / "download_logs" / f"acq_{args.phase}.jsonl"
    results = run_batch(jobs, args.tdms_root, max_workers=args.workers, log_path=log_file)
    ok_cnt = sum(1 for r in results if r["status"] != "failed")
    fail_rows = [r for r in results if r["status"] == "failed"]
    print(f"Phase [{args.phase}] complete: {ok_cnt}/{len(results)} ok, {len(fail_rows)} failed", flush=True)
    for fr in fail_rows[:10]:
        print("  FAIL:", fr["job_id"], fr["note"])


if __name__ == "__main__":
    main()
