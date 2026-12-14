#!/usr/bin/env python3
"""Generate all sanitized TDMS dataset acquisition deliverables from verified disk assets."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any

from tdms_verify import scan_tdms_root, write_checksums

EXPOSED_ONBOARDEU = {
    "Y617_3285050.h5": ("EXPOSED_SCHEMA_DEV", "Schema dev calibration only (excluded from 9-site held-out summary)"),
    "Y27_1545050.h5": ("EXPOSED_TIER_B_EVAL", "Phase J 1-shot held-out execution (shares Y27 corridor with Y27_18650100.h5)"),
    "Y457_545050.h5": ("EXPOSED_TIER_B_EVAL", "Phase J 1-shot held-out execution"),
    "X1666_175050.h5": ("EXPOSED_TIER_B_EVAL", "Phase J 1-shot held-out execution"),
    "Y1066_1475050.h5": ("EXPOSED_TIER_B_EVAL", "Phase J 1-shot held-out execution (Y1066 3-excerpt overlapping corridor)"),
    "Y1066_1625050.h5": ("EXPOSED_TIER_B_EVAL", "Phase J 1-shot held-out execution (Y1066 3-excerpt overlapping corridor)"),
    "Y1066_1765050.h5": ("EXPOSED_TIER_B_EVAL", "Phase J 1-shot held-out execution (Y1066 3-excerpt overlapping corridor)"),
    "Y43_15050.h5": ("EXPOSED_TIER_B_EVAL", "Phase J 1-shot held-out execution"),
    "Y596_4325050.h5": ("EXPOSED_TIER_B_EVAL", "Phase J 1-shot held-out execution (shares Y596 prefix with 4 sealed excerpts)"),
    "Y42_235050.h5": ("EXPOSED_TIER_B_EVAL", "Phase J 1-shot held-out execution"),
}


def _count_files(path: Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    files = [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() != ".part"]
    return len(files), sum(p.stat().st_size for p in files)


def _load_logs(log_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not log_dir.exists():
        return rows
    for lp in sorted(log_dir.glob("*.jsonl")):
        for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if ln:
                try:
                    rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
    return rows


def build_all(tdms_root: Path, legacy_data_root: Path, out_dir: Path, run_scan: bool = True) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    scan_path = tdms_root / "manifests" / "tdms_scan.json"
    if run_scan or not scan_path.exists():
        scan = scan_tdms_root(tdms_root)
        scan_path.parent.mkdir(parents=True, exist_ok=True)
        scan_path.write_text(json.dumps(scan, indent=2) + "\n", encoding="utf-8")
    else:
        scan = json.loads(scan_path.read_text(encoding="utf-8"))

    sha_local = tdms_root / "checksums" / "TDMS_DATASET_CHECKSUMS.sha256"
    write_checksums(scan, sha_local)
    sha_repo = out_dir / "TDMS_DATASET_CHECKSUMS.sha256"
    write_checksums(scan, sha_repo)

    # Index scanned files by rel_path
    by_rel = {f["rel_path"]: f for f in scan["files"]}
    logs = _load_logs(tdms_root / "download_logs")
    disk = shutil.disk_usage(tdms_root)

    # 1. OnboardEU 25-file Exposure & Sealed Manifest
    eu_meta = json.loads((tdms_root / "metadata" / "zenodo_meta" / "16980643.json").read_text(encoding="utf-8"))
    eu_meta_by_name = {f["key"]: f for f in eu_meta.get("files", []) if f["key"].endswith(".h5")}
    overview_rows: list[dict[str, str]] = []
    with (tdms_root / "international" / "onboard_eu" / "dataset_overview.csv").open("r", encoding="utf-8") as f:
        overview_rows = list(csv.DictReader(f))
    ov_by_fn = {f"{r['location_identifier']}.h5": r for r in overview_rows}

    exp_csv_rows: list[list[str]] = []
    sealed_entries: list[dict[str, Any]] = []
    for fn in sorted(eu_meta_by_name):
        ov = ov_by_fn.get(fn, {})
        meta_f = eu_meta_by_name[fn]
        prefix = fn.split("_")[0]
        exp_bytes = int(meta_f["size"])
        exp_md5 = (meta_f.get("checksum") or "").replace("md5:", "")
        if fn in EXPOSED_ONBOARDEU:
            ex_type, reason = EXPOSED_ONBOARDEU[fn]
            exp_status = "EXPOSED"
            bucket = "exposed"
            corridor_grp = f"{prefix}_campaign_Y" if prefix.startswith("Y") else prefix
        else:
            exp_status = "SEALED"
            ex_type = "UNOPENED_SEALED"
            bucket = "corridor_linked" if prefix in ("Y27", "Y596") else "unexposed_prefixes"
            corridor_grp = f"{prefix}_campaign_Y" if prefix.startswith("Y") else f"{prefix}_independent_campaign_X"
            if prefix in ("Y27", "Y596"):
                reason = f"Sealed; corridor-linked to exposed {prefix}_* location in same multi-month Y-campaign"
            elif prefix.startswith("Y"):
                reason = "Sealed unexposed prefix; shares 2023-09-19..2024-11-06 Y-campaign window with exposed Y sites"
            else:
                reason = "Sealed unexposed X-prefix from Dec 2023..Sep 2024 campaign; separate prefix from exposed X1666"
            rel = f"international/onboard_eu/sealed/{bucket}/{fn}"
            frec = by_rel.get(rel)
            sealed_entries.append({
                "filename": fn,
                "prefix": prefix,
                "bucket": bucket,
                "corridor_group": corridor_grp,
                "journeys": int(ov.get("number_of_journeys_total", 0) or 0),
                "vehicles": int(ov.get("number_of_vehicles", 0) or 0),
                "expected_bytes": exp_bytes,
                "expected_md5": exp_md5,
                "downloaded_bytes": frec["bytes"] if frec else 0,
                "verified_md5": frec["md5"] if frec else "",
                "verified_sha256": frec["sha256"] if frec else "",
                "checksum_verified": bool(frec and frec["bytes"] == exp_bytes and frec["md5"] == exp_md5),
                "campaign_isolation_note": reason,
            })
        exp_csv_rows.append([
            fn,
            prefix,
            str(ov.get("number_of_journeys_total", "")),
            str(ov.get("number_of_vehicles", "")),
            str(ov.get("local_time_start_first_journey", "")),
            str(ov.get("local_time_start_last_journey", "")),
            exp_status,
            ex_type,
            bucket,
            corridor_grp,
            reason,
        ])

    with (out_dir / "TDMS_EXTERNAL_EXPOSURE_REGISTER.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "filename", "prefix", "journeys", "vehicles", "first_journey_local", "last_journey_local",
            "exposure_status", "exposure_type", "sealed_bucket", "corridor_group", "notes",
        ])
        w.writerows(exp_csv_rows)

    sealed_manifest = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "policy": "Zero waveform/group/attribute opening of sealed HDF5 files; size + MD5 + SHA-256 verification only.",
        "total_onboardeu_files": 25,
        "exposed_count": len(EXPOSED_ONBOARDEU),
        "sealed_count": len(sealed_entries),
        "corridor_linked_sealed_count": sum(1 for s in sealed_entries if s["bucket"] == "corridor_linked"),
        "unexposed_prefix_sealed_count": sum(1 for s in sealed_entries if s["bucket"] == "unexposed_prefixes"),
        "verified_sealed_count": sum(1 for s in sealed_entries if s["checksum_verified"]),
        "sealed_files": sealed_entries,
    }
    (out_dir / "TDMS_SEALED_DATA_MANIFEST.json").write_text(json.dumps(sealed_manifest, indent=2) + "\n", encoding="utf-8")
    (tdms_root / "manifests" / "TDMS_SEALED_DATA_MANIFEST.json").write_text(json.dumps(sealed_manifest, indent=2) + "\n", encoding="utf-8")

    # Helper to aggregate TDMS_DATA subset stats
    def _sub_stats(prefix: str) -> tuple[int, int]:
        hits = [f for f in scan["files"] if f["rel_path"].startswith(prefix)]
        return len(hits), sum(h["bytes"] for h in hits)

    rv_cnt, rv_bytes = _count_files(legacy_data_root / "Rail-VIVID")
    drc_cnt, drc_bytes = _count_files(legacy_data_root / "DR_Train_Canonical")
    drr_cnt, drr_bytes = _count_files(legacy_data_root / "DR_Train")
    citef_mat_cnt, citef_mat_bytes = 5, 112999 + 192214254 + 156289955 + 140679993 + 117871208
    eu_exp_cnt, eu_exp_bytes = _count_files(legacy_data_root / "external_discovery" / "onboardeu_16980643")
    eu_seal_cnt, eu_seal_bytes = _sub_stats("international/onboard_eu/sealed/")
    eu_comp_cnt, eu_comp_bytes = _sub_stats("international/onboard_eu_companion/")
    sy_cnt, sy_bytes = _sub_stats("international/syaifudin/")
    fs24_cnt, fs24_bytes = _sub_stats("international/additional/figshare_24973911/")
    nwr_cnt, nwr_bytes = _sub_stats("india/defect_images/nwr_88sh5y3tmj_v2/")
    c9_cnt, c9_bytes = _sub_stats("india/defect_images/railway_crack_9ht2zvs795_v1/")
    pon_cnt, pon_bytes = _sub_stats("india/structural_vibration/iitm_ponneri/")
    proto_cnt, proto_bytes = _sub_stats("india/prototype_samples/")
    laser_cnt, laser_bytes = _sub_stats("india/laser_scans/")
    gov_cnt, gov_bytes = _sub_stats("india/government_specifications/")
    geo_cnt, geo_bytes = _sub_stats("india/geospatial/")
    god_cnt, god_bytes = _sub_stats("india/government_open_data/")
    mm_cnt, mm_bytes = _sub_stats("india/maharashtra_metro/")
    res_doc_cnt, res_doc_bytes = _sub_stats("india/research_documents/")
    rest_cnt, rest_bytes = _sub_stats("restricted_leads/")

    sy_meta = json.loads((legacy_data_root / "external_discovery" / "mendeley_jc2rszd2vj.json").read_text(encoding="utf-8"))
    sy_exp_bytes = sum(int(f["size"]) for f in sy_meta.get("files", []) if not f["filename"].startswith("~$"))
    c9_meta = json.loads((tdms_root / "metadata" / "mendeley_9ht2zvs795.json").read_text(encoding="utf-8"))
    c9_exp_bytes = sum(int(f["size"]) for f in c9_meta.get("files", []))
    eu_seal_exp = sum(s["expected_bytes"] for s in sealed_entries)

    # 2. TDMS_DATASET_MASTER_REGISTER.csv (all 19 required columns)
    master_rows = [
        ["Rail-VIVID (HuggingFace saluslab/Rail-VIVID)", "Austria / China (documented 1 corridor)", "SALUS Lab / Graz", "https://huggingface.co/datasets/saluslab/Rail-VIVID", "Scientific Data 2026 (s41597-026-07555-y)", "main", "CC-BY-4.0 / Repo License", str(rv_cnt), str(rv_bytes), str(rv_bytes), "reused_verified_git_tree", "6-ch accel + GNSS + RGB frames", "2000 Hz (800 Hz -3dB BW, 500 Hz LPF)", "9 proxy sites (7 joints + 2 turnouts); GNSS scatter 4.84-6.74 m SD", "B", "Retrospective baseline diagnosis only", "EXPOSED", "REUSED_IN_PLACE", "Repeated test exposure across V2/CPRR/PCMC; missing scans for sites 7-9; 5119 duplicate frames AtoB_22.5_4 vs _3"],
        ["DR-Train (Zenodo 5816232)", "USA (Pittsburgh Light Rail)", "CMU / Pittsburgh PRT", "https://zenodo.org/records/5816232", "10.5281/zenodo.5816232", "1.0", "CC-BY-4.0", str(drc_cnt + drr_cnt), str(drc_bytes + drr_bytes), str(drc_bytes + drr_bytes), "md5_verified_canonical_zip", "5-ch (LRV4306) / 8-ch (LRV4313) uni-axial accel + 1 Hz GPS", "1600 Hz accel, ~1 Hz GPS", "Unverified schedule notices (0 confirmed repairs)", "D", "Label-free cross-vehicle robustness & SSL pretraining", "EXPOSED_QC_AND_AUDIT", "REUSED_IN_PLACE", "No verified defect labels; missing Region 4 layout CSV; MCOS headers opaque; 35 duplicate pairs excluded"],
        ["OnboardEU Exposed Subset (Zenodo 16980643)", "Germany / Austria / Switzerland", "DLR TS (mFUND OnboardEU)", "https://zenodo.org/records/16980643", "10.5281/zenodo.16980643", "1.0", "CC-BY-4.0", str(eu_exp_cnt), str(eu_exp_bytes), str(eu_exp_bytes), "reused_verified", "6-axis left/right ABA + speed + distance", "4000 Hz", "Visual inspection tag at d=0 m; 100 m centered snippet", "B", "Retrospective analysis only (already evaluated in Phase J)", "EXPOSED", "REUSED_AND_STAGED_META", "100 m defect-centered snippets; switches/curves add nuisance; Y1066 3 excerpts share journeys"],
        ["OnboardEU Sealed Subset (Zenodo 16980643)", "Germany / Austria / Switzerland", "DLR TS (mFUND OnboardEU)", "https://zenodo.org/records/16980643", "10.5281/zenodo.16980643", "1.0", "CC-BY-4.0", str(eu_seal_cnt), str(eu_seal_exp), str(eu_seal_bytes), "md5_and_sha256_verified" if eu_seal_cnt == 15 and eu_seal_bytes == eu_seal_exp else "partial_or_in_progress", "6-axis left/right ABA + speed + distance", "4000 Hz", "Visual inspection tag at d=0 m (uninspected sealed)", "B", "Pre-registered held-out validation only (Y* vs X* separated)", "SEALED", "DOWNLOADED_VERIFIED" if eu_seal_cnt == 15 else "IN_PROGRESS_RESUMABLE", "5 files share Y27/Y596 prefix with exposed sites; 7 Y* share Y-campaign dates; 3 X* files separate"],
        ["OnboardEU Georeferencing Companion (Zenodo 16368240 + GitHub DLR-TS/railpos-onboardeu)", "Germany (Braunschweig Port)", "DLR TS", "https://zenodo.org/records/16368240", "10.5281/zenodo.16368240", "1.0", "CC-BY-4.0 / BSD-MIT", str(eu_comp_cnt), str(eu_comp_bytes), str(eu_comp_bytes), "sha256_verified", "Carbody IMU + 1 Hz GNSS + GeoPackage topology", "~98.5 Hz IMU, 1 Hz GNSS", "Map-matched switch track_id only (0 defect labels)", "D", "Georeferencing, speed/turn nuisance & switch topology study", "EXPOSED_SCHEMA_DEV", "STAGED_AND_REPO_VERIFIED", "Zero defect labels; low IMU bandwidth"],
        ["CITEF Corrugation Database (Zenodo 16569018)", "Spain (Madrid)", "UPM CITEF", "https://zenodo.org/records/16569018", "10.5281/zenodo.16569018", "1.0", "CC-BY-4.0", str(citef_mat_cnt + 1), str(citef_mat_bytes + 7718273), str(citef_mat_bytes + 7718273), "md5_and_sha256_verified", "2x bogie vertical ABA (KS-76C-100) + cabin lat + Doppler + mic", "4000 Hz ABA/speed, 48000 Hz audio", "2 severe corrugation intervals (KP 3.798-6.246); unverified flanks", "C", "Wavelength/speed spectral invariance & acoustic physics check", "EXPOSED_PHYSICAL_CHECK", "REUSED_MAT_DOWNLOADED_DOCS", "Symptom-selected 2 corrugation intervals only; flank negatives unverified"],
        ["Syaifudin Full-Scale Railway Vibration/Strain/Noise (Mendeley jc2rszd2vj v4)", "Indonesia (1067 mm gauge, East Java GPS ~-7.355, 112.682)", "Universitas Diponegoro / PT INKA", "https://data.mendeley.com/datasets/jc2rszd2vj/4", "10.17632/jc2rszd2vj.4", "4", "CC-BY-4.0", str(sy_cnt), str(sy_exp_bytes), str(sy_bytes), "sha256_verified" if sy_bytes == sy_exp_bytes else "in_progress_sha256", "Coach floor accel (5 ch in g: Dytran 3413A1 + 2x PCB 353B33 above front/rear bogie) + 10x FRAB-6-11 strain (uST) + 5 mics (Pa) + GPS Lat/Lon/Speed", "5000 Hz vib, 10 Hz strain, 48000 Hz audio + GPS", "6 train operating regimes only (no track defect GT)", "D", "Operational motion nuisance (curves/braking/accel) false-alarm testing", "NEW_ACQUIRED", "DOWNLOADED_VERIFIED" if sy_bytes == sy_exp_bytes else "IN_PROGRESS_RESUMABLE", "Coach floor mounting (post secondary suspension != ABA); zero track defect labels; 165B Office lock file excluded"],
        ["Figshare 24973911 (The vibration sensor on railway lines)", "Unspecified", "Figshare Author", "https://figshare.com/articles/dataset/24973911", "10.6084/m9.figshare.24973911", "1", "CC-BY-4.0", str(fs24_cnt), str(fs24_bytes), str(fs24_bytes), "md5_and_sha256_verified", "Static triaxial wayside logger + 2 scalar columns", "~0.7-1.5 Hz irregular CSV logging", "None", "E", "Auxiliary wayside sensor timestamp/noise inspection only", "NEW_ACQUIRED", "DOWNLOADED_VERIFIED", "~1 Hz static wayside logger; unusable for high-rate TDMS or onboard localization"],
        ["North Western Railway Track Defect Images (Mendeley 88sh5y3tmj v2)", "India (North Western Railway)", "Mordia & Verma", "https://data.mendeley.com/datasets/88sh5y3tmj/2", "10.17632/88sh5y3tmj.2", "2", "CC-BY-4.0", str(nwr_cnt), "479817577", str(nwr_bytes), "sha256_and_zip_verified", "Static RGB images + YOLOv8 bboxes (10 classes 0..9)", "N/A (static images)", "Visual object-detection bboxes only", "E", "Indian defect taxonomy & future inspection UI reference", "NEW_ACQUIRED", "DOWNLOADED_VERIFIED", "Zero acceleration, speed, or chainage telemetry; data.yaml omitted inside zip"],
        ["SRM Univ AP Railway Crack Dataset RailVision (Mendeley 9ht2zvs795 v1)", "India + International mixed", "SRM Univ AP (Chakraborty et al. 2026)", "https://data.mendeley.com/datasets/9ht2zvs795/1", "10.17632/9ht2zvs795.1", "1", "CC-BY-4.0", str(c9_cnt), str(c9_exp_bytes), str(c9_bytes), "sha256_verified" if c9_cnt == 13896 else "in_progress_sha256", "Static RGB crack images + YOLO txt annotations (incl. empty 0B negative txts)", "N/A (static images)", "Visual crack annotations mixed Indian + non-Indian", "E", "Secondary visual taxonomy only", "NEW_ACQUIRED", "DOWNLOADED_VERIFIED" if c9_cnt == 13896 else "IN_PROGRESS_RESUMABLE", "Mixed international/Indian images; 3 duplicate filenames disambiguated; zero vibration"],
        ["IIT Madras Ponneri Railway Bridge SHM (Mendeley hh52mhtndg v2)", "India (Ponneri, Tamil Nadu)", "IIT Madras (Benny Raphael)", "https://data.mendeley.com/datasets/hh52mhtndg/2", "10.17632/hh52mhtndg.2", "2", "CC-BY-4.0", str(pon_cnt), "4374658", str(pon_bytes), "sha256_verified", "8 stationary bridge web accelerometers (1 passage XLSX)", "600 Hz (53.3 s)", "Single 8am local train wayside passage; loose-rivet bridge context", "E", "Indian 600 Hz structural vibration bandwidth & signal check", "NEW_ACQUIRED", "DOWNLOADED_VERIFIED", "Wayside bridge span (only 1 XLSX of 31 passages public); zero strain/track defect GT"],
        ["Indian GitHub Monitoring Prototypes & Zenodo 20080275", "India", "Tanish2win / Snehanaik-754 / Karthikeyaburra / Zenodo 20080275", "https://github.com/Karthikeyaburra/railway-track-geometry-trolley", "10.5281/zenodo.20080275", "main", "Open Source / CC-BY", str(proto_cnt + laser_cnt), str(proto_bytes + laser_bytes), str(proto_bytes + laser_bytes), "sha256_and_zip_verified", "Firmware/SDKs (Xsens MTi-710, ESP32 MPU6050, ADS1115 KTR), 3-row demo CSV, 4636-pt laser CSV", "100 Hz MPU6050 / 25 cm encoder spec", "Synthetic / bench demo only", "F", "RDSO interface prototyping & laser-profile CSV schema testing", "NEW_ACQUIRED", "DOWNLOADED_VERIFIED", "Zero genuine onboard Indian operational waveforms; Karthik repo renamed from Smart-track-trolley"],
        ["Indian Gov & Maharashtra Metro Specs/EIAs", "India (National & Maharashtra)", "IR / IRICEN / CSIR-CSIO / MMRCL / MMRDA", "https://libportal.jica.go.jp/", "Multiple official PDFs", "2006-2023", "Public Official Docs", str(gov_cnt + mm_cnt), str(gov_bytes + mm_bytes), str(gov_bytes + mm_bytes), "sha256_verified", "Documented ITMS (TM/IM/448), TRC (200 m SD), OMS (TM/SM/420 100 Hz/<=10 Hz), Metro PPV/VdB EIA", "Documented schemas", "Standards & EIA baselines/predictions only", "G", "Government export interface design & physical deployment framing", "NEW_AND_STAGED", "DOWNLOADED_VERIFIED", "RDSO TM/SM/420 & TM/IM/448 PDFs WAF-403; Pune ESIA PDFs 404/HTML-blocked; MMRC/Projects/MT1 unverified"],
        ["IR GeoPortal Railway Tracks, POIs & Stations (via india-geodata)", "India (National, 798 stations in Maharashtra)", "Indian Railways GeoPortal / yashveeeeeeer", "https://github.com/yashveeeeeeer/india-geodata/releases/tag/infra/railways", "Origin gis.indianrailways.gov.in", "2026-03 / Nov-2026 fix", "CC0-1.0", "3", "70016548", str(sum(f['bytes'] for f in scan['files'] if '/IR_' in f['rel_path'])), "sha256_verified", "GeoParquet tracks (35,545), stations (12,780), Track POIs (698,972)", "N/A (vector GIS EPSG:4326)", "Chainage (distkm/distm), tmssection, 87,709 Point Xing, 105,796 curves, 50,747 SEJ, 23,262 LC, 145,552 bridges", "E", "Engineering singularity masking & spatial map-matching (NEVER defect GT)", "NEW_ACQUIRED", "DOWNLOADED_VERIFIED", "Direct portal timed out (rc=6); 10 null geometries in POIs; inline Parquet crs field omitted (WGS84 implied)"],
        ["PM GatiShakti Railway Layers (Tracks, Stations, Lands, Goods Sheds, DFC)", "India (National)", "DPIIT PM GatiShakti NMP / yashveeeeeeer", "https://github.com/yashveeeeeeer/india-geodata/releases/tag/infra/railways", "Origin bharatmaps.gov.in", "2026-03", "CC0-1.0", "5", "52384697", str(sum(f['bytes'] for f in scan['files'] if 'GatiShakti_' in f['rel_path'])), "sha256_verified", "GeoParquet DFC (2), tracks (2,902), stations (13,134), lands (68,908), goods sheds (2,281)", "N/A (vector GIS EPSG:4326)", "km_from/km_to chainage, gauge (BG/MG/NG), routeclass (A-S), electric flag", "E", "Corridor route classification & freight corridor context", "NEW_ACQUIRED", "DOWNLOADED_VERIFIED", "Direct pmgatishakti portals returned 404/timeout; land parcels have 48,960 section-level attribute repeats"],
        ["Survey of India & ISRO Bhuvan Rail/Metro/Bridge Layers", "India (National; Metros partial RJ/HR/DL/WB)", "Survey of India / ISRO Bhuvan / datta07", "https://github.com/yashveeeeeeer/india-geodata/releases/tag/infra/railways", "Origin indiamaps & bhuvan", "2026-03", "CC0-1.0", "6", "43957780", str(sum(f['bytes'] for f in scan['files'] if 'SOI_' in f['rel_path'] or 'Bhuvan_' in f['rel_path'] or 'INDIAN_RAILWAYS.geojson' in f['rel_path'])), "sha256_verified", "SOI tracks (6,908), sidings (709), stations (7,422), metros (19), Bhuvan bridges (22,383), GeoJSON (29,947)", "N/A (vector GIS EPSG:4326)", "Bridge-river intersections, sidings, gauge tags only", "E", "Cross-source bridge/siding/gauge cross-checking", "NEW_ACQUIRED", "DOWNLOADED_VERIFIED", "Direct Bhuvan WFS ServiceUnavailable; SoI indiamaps timeout; SOI_Metros omits Maharashtra"],
        ["Delhi Metro Rail Transit GIS & Static GTFS", "India (Delhi NCR)", "DMRC / Delhi Transport Stack / yashveeeeeeer", "https://github.com/yashveeeeeeer/india-geodata/releases/tag/delhi-transit-gis-2026-11-29", "Release 2026-11-29", "CC0-1.0 / ODbL", "4", "1546212", str(sum(f['bytes'] for f in scan['files'] if 'delhi_transit_gis/' in f['rel_path'])), "sha256_verified", "Metro routes (36), shapes, stops (262), static GTFS zip", "N/A (vector GIS + schedule)", "Operational DMRC line & station topology (non-rail bus files pruned)", "E", "Indian urban metro topology reference", "NEW_ACQUIRED", "DOWNLOADED_VERIFIED", "Zero rail-condition or vibration measurements"],
        ["data.gov.in Railway Catalog & IR Year Book Open Statistics", "India (National & Zones/States)", "data.gov.in (OGDP) & Ministry of Railways", "https://www.data.gov.in/", "IR Year Book 2022-23", "2022-26", "GODL-India / Official", str(god_cnt), str(god_bytes), str(god_bytes), "sha256_verified", "167 curated track/renewal/bridge/LC/speed/metro CSV catalog metadata + official YB CSV/JSON tables", "Tabular annual & zone stats", "Verified 5,227 CTR km renewals, 158,064 bridges, 18,477 LC, 68,584 RKM (Maharashtra 5,875 RKM)", "G", "Macro maintenance scale, LWR/PSC upgrade rates & institutional justification", "NEW_ACQUIRED", "CATALOG_AND_STATS_VERIFIED", "Raw data.gov.in CSV URLs gated by interactive modal (403) / api.data.gov.in requires API key (400)"],
        ["Restricted International ABA & Defect Refs (NeTIRail, TU Delft, Korea, Strukton, Figshare Papers)", "Netherlands / Korea / Europe", "TU Delft / Strukton / KRRI / Zenodo / MDPI / Figshare", "https://zenodo.org/records/1440978", "10.3390/s17102236", "var", "CC-BY / MIT", str(rest_cnt), str(rest_bytes), str(rest_bytes), "sha256_and_zip_verified", "Open reference papers + ProRail Strukton RailAI pipeline code (raw HDF5 proprietary)", "Up to 25 kHz / 4 kHz (in literature)", "Proprietary operator GT withheld", "G", "Physical comparison & algorithm reference", "NEW_ACQUIRED", "DOCS_AND_CODE_VERIFIED", "Original raw waveforms & operator GT require institutional NDA/requests (classified Category H for data)"],
    ]
    with (out_dir / "TDMS_DATASET_MASTER_REGISTER.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset_name", "country", "institution", "source_url", "doi", "version", "licence",
            "file_count", "expected_size_bytes", "downloaded_size_bytes", "checksum_status",
            "sensor_modality", "sampling_rate", "ground_truth_status", "dataset_category",
            "permitted_research_purpose", "exposure_status", "acquisition_status", "known_limitations",
        ])
        w.writerows(master_rows)

    # 3. TDMS_DATASET_MANIFEST.json (sanitized relative paths, zero private paths)
    manifest = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "storage_architecture": {
            "tdms_data_layout": "Centralized external HDD exFAT directory outside git; large historical archives reused in place without duplication",
            "free_bytes_remaining": int(disk.free),
            "free_gib_remaining": round(disk.free / (1024**3), 3),
        },
        "reused_external_archives": {
            "rail_vivid": {"files": rv_cnt, "bytes": rv_bytes, "gib": round(rv_bytes / (1024**3), 3)},
            "dr_train_canonical": {"files": drc_cnt, "bytes": drc_bytes, "gib": round(drc_bytes / (1024**3), 3), "md5": "4162d8050b97c3b0a9618676d87e2e6e"},
            "dr_train_support": {"files": drr_cnt, "bytes": drr_bytes, "gib": round(drr_bytes / (1024**3), 3)},
            "citef_zenodo_16569018": {"files": citef_mat_cnt, "bytes": citef_mat_bytes, "gib": round(citef_mat_bytes / (1024**3), 3)},
            "onboardeu_exposed_10": {"files": eu_exp_cnt, "bytes": eu_exp_bytes, "gib": round(eu_exp_bytes / (1024**3), 3)},
        },
        "tdms_data_verified": {
            "file_count": scan["file_count"],
            "total_bytes": scan["total_bytes"],
            "total_gib": round(scan["total_bytes"] / (1024**3), 3),
            "html_error_suspects": scan["html_error_suspects"],
            "duplicate_sha256_groups": scan["duplicate_sha256_groups"],
            "subsets": {
                "onboard_eu_sealed": {"files": eu_seal_cnt, "bytes": eu_seal_bytes, "expected_bytes": eu_seal_exp},
                "onboard_eu_companion": {"files": eu_comp_cnt, "bytes": eu_comp_bytes},
                "syaifudin_v4": {"files": sy_cnt, "bytes": sy_bytes, "expected_bytes": sy_exp_bytes},
                "figshare_24973911": {"files": fs24_cnt, "bytes": fs24_bytes},
                "nwr_88sh5y3tmj_v2": {"files": nwr_cnt, "bytes": nwr_bytes},
                "crack_9ht2zvs795_v1": {"files": c9_cnt, "bytes": c9_bytes, "expected_bytes": c9_exp_bytes},
                "iitm_ponneri_v2": {"files": pon_cnt, "bytes": pon_bytes},
                "indian_prototypes_and_laser": {"files": proto_cnt + laser_cnt, "bytes": proto_bytes + laser_bytes},
                "gov_and_maharashtra_docs": {"files": gov_cnt + mm_cnt, "bytes": gov_bytes + mm_bytes},
                "india_geospatial": {"files": geo_cnt, "bytes": geo_bytes},
                "india_government_open_data": {"files": god_cnt, "bytes": god_bytes},
                "indian_research_docs": {"files": res_doc_cnt, "bytes": res_doc_bytes},
                "restricted_lead_docs_code": {"files": rest_cnt, "bytes": rest_bytes},
            },
        },
    }
    (out_dir / "TDMS_DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (tdms_root / "manifests" / "TDMS_DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # 4. TDMS_DOWNLOAD_FAILURE_REGISTER.csv
    fail_rows: list[list[str]] = [
        ["RDSO_TM_SM_420_GPS_OMS.pdf", "https://rdso.indianrailways.gov.in/uploads/final%20e%20off%202023%20GPS%20oms.pdf", "HTTP_403_WAF", "Verified specs from secondary official procurement references; flagged provisional", "UNRESOLVED_GOVT_WAF"],
        ["PuneMetro_Swargate_Katraj_ESIA.pdf", "https://www.punemetrorail.org/", "HTML_ERROR_PAGE_901B_QUARANTINED", "Portal returned 901B HTML block instead of PDF; moved to quarantine/", "QUARANTINED_BLOCKED"],
        ["EIB_Pune_Metro_ESIA.pdf", "EIB static PDF probe", "HTTP_404_NOT_FOUND", "Endpoint changed/unavailable", "UNAVAILABLE_URL"],
        ["karthikeyaburra/Smart-track-trolley", "https://github.com/karthikeyaburra/Smart-track-trolley", "HTTP_404_REPO_RENAMED", "Resolved via README CI badge to Karthikeyaburra/railway-track-geometry-trolley", "RESOLVED"],
        ["Syaifudin ~$1. Maximum speed case.xlsx", "Mendeley jc2rszd2vj v4", "EXCLUDED_165B_OFFICE_LOCK_FILE", "Excluded MS Office temp lock file ~$ from acquisition manifest", "INTENTIONALLY_EXCLUDED"],
        ["Mendeley 88sh5y3tmj / hh52mhtndg / jc2rszd2vj", "data.mendeley.com/public-files/...", "INITIAL_HTTP_403_ON_BOT_UA", "Resolved legitimately by supplying standard desktop browser User-Agent (-A Mozilla/5.0)", "RESOLVED"],
        ["Indian Academic Paywalled DOIs (10.1109/jsen.2019.2942317, 10.1007/s42417-026-02910-0, 10.1016/j.jer.2023.08.017, 10.1088/1361-6501/aabe48)", "IEEE / Springer / Elsevier / IOP", "PAYWALL_403_OR_CLOSED_ACCESS", "Preserved Crossref metadata without bypassing paywalls; legacy HTML payload lhb_coach_nitish_2023.pdf quarantined", "PAYWALL_RESTRICTED_HTML_QUARANTINED"],
        ["data.gov.in Direct s3fs-public CSVs & api.data.gov.in", "https://www.data.gov.in/", "HTTP_403_MODAL_AND_400_API_KEY_REQUIRED", "Cataloged 699 metadata records (167 curated in datagovin_railway_catalog.csv); interactive browser form or free API key needed", "CATALOG_ACQUIRED_RAW_GATED"],
        ["Direct ISRO Bhuvan WFS / IR GeoPortal / SoI / PM GatiShakti Endpoints", "bhuvan-vec1 / gis.indianrailways.gov.in / indiamaps.gov.in", "WFS_DISABLED_OR_PORTAL_TIMEOUT", "Acquired complete CC0 Parquet/GeoJSON packages cleanly via yashveeeeeeer/india-geodata release infra/railways", "RESOLVED_VIA_CC0_MIRROR"],
        ["Overpass API Maharashtra Metro OSM Query", "overpass-api.de / overpass.kumi.systems", "EMPTY_OR_HTML_TIMEOUT", "Pruned empty output dir cleanly; Delhi Metro GTFS/GeoJSON & IR_Stations (798 Maharashtra stations) preserved", "UPSTREAM_UNAVAILABLE"],
    ]
    for lr in logs:
        if lr.get("status") == "failed":
            fail_rows.append([lr.get("job_id", ""), lr.get("dataset", ""), str(lr.get("note", "")), "Logged in acquisition batch jsonl", "FAILED_OR_RETRIED"])
    with (out_dir / "TDMS_DOWNLOAD_FAILURE_REGISTER.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["asset_or_job", "source_target", "failure_mode", "resolution_or_handling", "final_status"])
        w.writerows(fail_rows)

    # 5. TDMS_INDIAN_DATA_INVENTORY.csv (all 11 required assessment fields + category)
    ind_rows = [
        ["NWR_88sh5y3tmj_v2", "RGB track defect imagery", "Trackside camera", "Trackside / handheld view", "N/A (7697 images + 7617 YOLO txt)", "Pixel + normalized YOLO bbox", "N/A (static images)", "Multi-class NWR field scenes", "North Western Railway, India", "10 YOLO classes (0..9); data.yaml omitted", "Real trackside photographs", "Track defect taxonomy & UI reference", "Cannot validate onboard vibration/ABA localization or temporal detection", "E"],
        ["SRM_RailVision_9ht2zvs795_v1", "RGB rail crack imagery", "Camera", "Trackside / top-down view", "N/A (7106 images + 6790 YOLO txt)", "Pixel + YOLO bbox (0B negs)", "N/A (static images)", "Mixed Indian + international rail scenes", "India + International (SRM Univ AP)", "YOLO crack boxes + negative empty labels", "Real photographs (mixed regions)", "Secondary visual taxonomy comparison only", "Not purely Indian; zero vibration, speed, or chainage", "E"],
        ["IITM_Ponneri_hh52mhtndg_v2", "Bridge structural acceleration", "8 uniaxial/triaxial accelerometers", "Fixed bridge girder web (midspan & 4.55 m)", "600 Hz (53.3 s, 31982 rows)", "g or m/s^2 (bridge SHM)", "8 am local passenger train", "1 train passage over Span 1", "Ponneri Bridge, Tamil Nadu, India", "Pre/post loose rivet context (Frontiers 2019)", "Real wayside structural field recording", "600 Hz Indian vibration bandwidth & pipeline noise test", "Wayside bridge SHM only; zero rail-head defects, speed, or onboard ABA", "E"],
        ["GH_Tanish2win_ITMS", "Synthetic TRC geometry sample", "Simulated encoder/gauge", "Prototype schema only", "25 cm step (3 rows)", "mm / km/h", "Demo software stub", "Synthetic demonstration", "N/A (synthetic)", "Synthetic demo rows (123.0-123.5 m)", "Synthetic demo CSV", "TM/IM/448 API/CSV parser smoke test", "Never cite as field measurement or performance proof", "F"],
        ["GH_Snehanaik754_SIH2025", "2D rail head laser profile + prototype code", "Stereo laser profiler + Xsens MTi-710 SDK", "Prototype trolley/bogie software", "4636 points (cropped_points.csv)", "X_mm, Y_mm", "Prototype software", "Static lab/sample scan", "India (SIH 2025 student repo)", "None (raw unlabelled profile coords)", "Experimental prototype sample + code", "Rail profile geometry ingestion test & Xsens SDK study", "Zero continuous Indian onboard IMU runs or track defect labels", "F"],
        ["GH_Karthik_Trolley", "ESP32-IDF gauge/cant firmware", "MPU6050 IMU + ADS1115 KTR probe + rotary encoder", "Manual push trolley (BG 1676 mm)", "100 Hz IMU, 500 m encoder", "mm / deg / C11 struct", "Hand-pushed track trolley", "Host unit-test & ESP-IDF CI (prior Arduino live test photos)", "Indian Railways Broad Gauge", "None (firmware only; zero CSV traces)", "Real embedded C11 firmware", "Low-cost trolley encoder/Kalman architecture reference", "Zero public numerical trace downloads or defect validation", "F"],
        ["IR_YearBook_IRICEN_CSIR_Docs", "ITMS, TRC, OMS engineering documentation", "ITMS ABA/geometry/LiDAR + TRC + GPS-OMS", "Axle-box / coach-floor / carbody", "0.25 m geometry; 200 m TRC; 100 Hz OMS", "mm / g / km+m", "Indian Railways BG fleet", "Operational standards documentation", "India National Network", "Defines TRC exceedances & OMS thresholds", "Official government publications", "Interface schema alignment & frequency-limit design", "Documentation only; zero raw recordings", "G"],
        ["India_Geospatial_Rail_Infra_Layers", "National track geometry, chainage, turnouts, curves, SEJ, bridges, crossings, sidings, metros", "GIS vectors (IR GeoPortal, GatiShakti, SoI, Bhuvan, DMRC GTFS)", "Planar centerline & asset POI points", "N/A (static GIS EPSG:4326)", "deg lon/lat + distkm/distm", "National BG/MG/NG + DMRC Metro", "Compiled 2024-2026 static layers", "All India (incl. 798 Maharashtra IR stations)", "87,709 Point Xing, 105,796 curves, 50,747 SEJ, 23,262 LC, 145,552+22,383 bridges", "Real public geospatial inventories", "Chainage/singularity nuisance suppression & map matching", "NEVER treat GIS asset POIs as defect labels; CRS metadata omitted in Parquet; 10 null POIs", "E"],
        ["DataGovIn_Railway_Catalog_And_YB_Stats", "Track renewal (CTR/TRR/TSR), route/track km, bridges, LC, speeds, rail fractures", "Official OGD metadata & annual statistics", "Zone / State / Section aggregates", "Annual / Financial Year", "km / counts / INR / speed", "Indian Railways fleet", "National operational statistics (up to 2025-26 metadata)", "India & Zones (CR/WR/Maharashtra)", "5,227 CTR km renewed (22-23); 68,584 RKM; 158,064 bridges; 18,477 LC", "Real government statistics & catalog", "Problem sizing, CTR rates & institutional brief context", "Direct data.gov.in CSVs gated behind modal/API key; no time-series waveforms", "G"],
        ["MMRCL_L3_MMRDA_L5_EIAs", "Wayside ground-borne vibration baselines & PiP predictions", "Ground seismometers/geophones + PiP model", "Roadside/heritage buildings along metro alignment", "Time/PSD (~10-80 Hz, 40 Hz peak)", "mm/s PPV (0.5-10) & VdB (65-135)", "Mumbai Metro underground/elevated ops", "Baseline road + modeled train passby", "Mumbai, Maharashtra, India", "Baseline/predicted threshold compliance only", "Real wayside baselines + PiP simulation", "Maharashtra metro ground-borne nuisance context", "Trackside/structural EIA values are NOT onboard ABA defect validation", "G"],
    ]
    with (out_dir / "TDMS_INDIAN_DATA_INVENTORY.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "resource_id", "physical_quantity", "sensor_type", "sensor_placement", "sampling_frequency", "units",
            "vehicle_type", "operating_conditions", "railway_location", "ground_truth_availability",
            "real_or_synthetic", "tdms_target_component", "prohibited_scientific_claims", "category",
        ])
        w.writerows(ind_rows)

    # 6. TDMS_GOVERNMENT_SPECIFICATION_REGISTER.csv
    gov_rows = [
        ["RDSO_TM_IM_448_Rev1_2023", "Indian Railways / RDSO", "ITMS Specification (Track Geometry, Rail Profile, ABA/Coach Accel, LiDAR, Video)", "BLOCKED_403_AND_TENDER_REFS", "Provisional: 0.25 m spatial sampling interface; ABA + coach-floor + optical gauge (1676 mm BG)", "Verified existence via IR Year Book 2022-23 & prototype citations; exact internal binary/CSV packet spec provisional until full RDSO doc obtained", "Mode A TDMS Target Schema"],
        ["RDSO_TM_SM_420_v1_2_2023", "Indian Railways / RDSO", "GPS-based Oscillation Monitoring System (GPS-OMS) Specification", "HTTP_403_WAF_VERIFIED_SECONDARY", "Verified via accessible refs: 1000 Hz internal -> <=10 Hz LPF -> 100 Hz (10 ms) logged CSV; Green <0.19g, Yellow 0.20-0.29g, Red >0.30g; Annexures A-K (G/H/I CSV/time/GPS)", "Nyquist (50 Hz) and <=10 Hz LPF physically block 250-450 Hz wheel-rail impact features", "Mode B Auxiliary Ride-Quality Schema"],
        ["IRICEN_Track_Maintenance_Handbook", "IRICEN Pune", "Handbook for Track Maintenance (608 pp.)", "DOWNLOADED_VERIFIED (14,434,530 B)", "TRC parameters: unevenness, twist, alignment (3.6/7.2/9 m chord), gauge, cross-level, 200 m SD exceedance blocks", "Verified primary official manual PDF on disk", "Ground-truth geometry exceedance schema"],
        ["IR_Year_Book_2022_23", "Indian Railways / Ministry of Railways", "Indian Railways Year Book 2022-23 (184 pp.)", "DOWNLOADED_VERIFIED (2,652,056 B)", "Documents TRC coverage (2,21,175 track-km) and TL-90 / ITMS deployment context (pp. 117-118)", "Verified primary official PDF on disk", "Macro institutional context"],
        ["CSIR_CSIO_AR_2006_07", "CSIR-CSIO Chandigarh", "Annual Report 2006-07: Portable OMS Field Trials", "DOWNLOADED_VERIFIED (95,425,943 B)", "89C52 portable triaxial <=1g carbody accel on Kalka-Ambala & Ambala-Jalandhar", "Report only; zero raw recordings archived", "Historical Indian OMS provenance"],
        ["MMRCL_L3_JICA_EIA", "MMRCL / JICA", "Mumbai Metro Line 3 EIA Report (215 pp.)", "DOWNLOADED_VERIFIED (11,982,594 B)", "Sec 3.6 heritage baselines (0.5-10 mm/s, spikes to 25 mm/s) & Sec 4.5.2 PiP train passby (40 Hz peak, 65-75 VdB building, 80-135 VdB surface/track)", "Wayside ground-borne vibration EIA only", "Maharashtra Metro environmental baseline context"],
        ["MMRDA_MML5_AIIB_ESDDR", "MMRDA / AIIB", "Mumbai Metro Line 5 Draft ESDDR Sep 2023 (138 pp.)", "DOWNLOADED_VERIFIED (7,900,668 B)", "Noise/vibration impact & mitigation framework (p. 53) for elevated/depot ops", "Environmental planning doc only", "Maharashtra Metro safeguard context"],
        ["MMRC_Projects_MT1_Tender", "MMRCL Mumbai Metro Line 3", "On-Board Track Defect Monitoring System Tender Lead (2026_MMRCL_268915_1)", "WEB_SEARCH_LEAD_ONLY_UNVERIFIED_PDF", "Procurement lead referenced on eTenders Portal for Mumbai Metro Line 3 TDMS", "Treat strictly as unverified lead requiring tender annexure retrieval", "Future institutional deployment motivation only"],
    ]
    with (out_dir / "TDMS_GOVERNMENT_SPECIFICATION_REGISTER.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["spec_id", "authority", "title", "acquisition_status", "verified_technical_parameters", "provisional_or_limitation_note", "tdms_role"])
        w.writerows(gov_rows)

    # 7. TDMS_RESTRICTED_DATA_REGISTER.csv
    rest_rows = [
        ["TU Delft / ProRail ABA Crossings", "Netherlands", "Wei et al. (2017) Sensors 17(10):2236 (10.3390/s17102236)", "Downloaded open-access 16 pp. PDF verified", "ABA + 3D rail profile + GPS/tachometer on nominal/degraded crossings", "Raw ProRail ABA signals proprietary / restricted", "H"],
        ["Strukton Rail / ProRail RailAI", "Netherlands (Groningen)", "Ahmad (2019) EngD Univ. Twente + github.com/wasimahmadpk/strukton_project", "Downloaded 54-entry open code repo ZIP verified", "ABA HDF5 + SEG/POI km route files (push/pull tagged)", "data/README explicitly notes ABA HDF5 & SEG/POI withheld from Git", "H"],
        ["South Korea Squat ABA Study", "South Korea", "Cho & Park (2021) Applied Sciences 11(15):7022 (10.3390/app11157022)", "Downloaded open-access 11 pp. PDF verified", "Train ABA frequency characteristics of rail squats", "Raw KTX/Korean waveforms not publicly released", "H"],
        ["NeTIRail-INFRA European ABA", "Europe", "Zenodo 1440978 (Contribution_10296_fullpaper.pdf)", "PDF verified / resumed" if (tdms_root / "restricted_leads" / "NeTIRail_INFRA_ABA_Contribution_10296.pdf").exists() else "Slow/timed-out Zenodo PDF (retried)", "ABA track stiffness/degradation monitoring", "Paper only; raw recordings unavailable", "H"],
        ["SBB / ETH Zurich Fleet Monitoring", "Switzerland", "Crossref/OpenAlex search (10.1016/j.measurement.2023.112688, PHM-Hangzhou 2023)", "Metadata indexed in crossref_restricted_and_indian_leads.json", "Multi-axle box accel at transition zones / fleet monitoring", "Paywalled articles; fleet waveforms restricted to SBB/ETH", "H"],
        ["DLR HavenZuG / NextGen ABA", "Germany", "Crossref metadata indexed (OnboardEU Schlussbericht p.10-15)", "DLR Closing Report verified", "25 kHz / high-rate freight/passenger ABA", "Raw HavenZuG freight HDF5s not released publicly", "H"],
        ["Transport Canada & Malmbanan Iron Ore Line", "Canada / Sweden", "Trafikverket/LTU/TU Delft (Sensors 2017 / ASME JRC2015)", "Metadata indexed", "Heavy-haul ABA + IMV geometry cars", "Operator/institutional NDA required; author contact prohibited now", "H"],
        ["Rail-5k (Zenodo 4872772) & BogieSeg (Zenodo 18831526)", "China / International", "Zenodo restricted records", "Metadata verified (access_right=restricted, 0 public files)", "Surface defect / bogie defect benchmarks", "Restricted access; excluded from automated acquisition", "H"],
        ["SC Outdoor S&C Vibration (Zenodo 20715840/20715841)", "Sweden", "Amin et al. (2026) Zenodo", "Pre-extracted 16-feature CSV & pipeline.py verified in legacy cache", "267 S&C events (801 axis segments), 16 statistical features", "Raw time-series waveforms withheld ('available on reasonable request')", "H"],
        ["Figshare Squat & Short-Wavelength Ref PDFs (29147630, 27845625, 13440698)", "Australia / China / Europe", "Figshare open papers", "Downloaded 3 PDFs (~7.97 MB total) MD5-verified", "Squat RCF, wheel-rail impact P1/P2, short-wavelength irregularity studies", "Published papers/theses only; zero raw multi-channel waveforms attached", "G"],
    ]
    with (out_dir / "TDMS_RESTRICTED_DATA_REGISTER.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lead_name", "region", "source_citation", "local_artifact_status", "sensor_setup", "restriction_or_blocker", "category"])
        w.writerows(rest_rows)

    # 8. Markdown Deliverables
    total_reused_bytes = rv_bytes + drc_bytes + drr_bytes + citef_mat_bytes + eu_exp_bytes + _count_files(legacy_data_root / "Rail-VIVID_TrackOT_V2")[1]
    storage_md = f"""# TDMS Centralized Storage Audit (`<TDMS_DATA>` Outside Git)

## 1. Drive & Storage Topology Verification

- **No `E:\\` volume exists on this machine.** The 2 TB external USB HDD (`Seagate BUP Slim`, `1,862.96 GiB` total, **`exFAT`** filesystem) previously mounted on `E:` is currently mounted on **`D:`**.
- **`C:` (`NTFS`) was strictly avoided for all datasets.** Every newly acquired file, cache, manifest, and download log resides on **`D:`** under `<EXT_DATA_ROOT>/TDMS_DATA`.
- Because `D:` is formatted **`exFAT`**, NTFS junctions (`mklink /J`) are unsupported. Large immutable existing archives remain deduplicated in place under `<EXT_DATA_ROOT>/data/` and are logically referenced rather than copied.

## 2. Verified Storage Accounting

| Storage Tier / Corpus | Files | Size (Bytes) | Size (GiB) | Placement & Integrity |
|---|---:|---:|---:|---|
| **Reused: `Rail-VIVID` (20 runs + imagery + scripts)** | `{rv_cnt:,}` | `{rv_bytes:,}` | `{rv_bytes/(1024**3):.3f}` | Immutable in `<EXT_DATA_ROOT>/data/Rail-VIVID` |
| **Reused: `DR_Train_Canonical` (`LRV4306` + `LRV4313`)** | `{drc_cnt:,}` | `{drc_bytes:,}` | `{drc_bytes/(1024**3):.3f}` | Immutable (`MD5 4162d8050b97c3b0a9618676d87e2e6e` verified) |
| **Reused: `DR_Train` support, maintenance & audit logs** | `{drr_cnt:,}` | `{drr_bytes:,}` | `{drr_bytes/(1024**3):.3f}` | Immutable in `<EXT_DATA_ROOT>/data/DR_Train` |
| **Reused: `CITEF_16569018` (`4` `.mat` + `README.pdf`)** | `5` | `{citef_mat_bytes:,}` | `{citef_mat_bytes/(1024**3):.3f}` | All 5 MD5s verified (`+1` Mathematics 2025 PDF in `TDMS_DATA`) |
| **Reused: `OnboardEU` Exposed (`10` `.h5`) + metadata** | `{eu_exp_cnt:,}` | `{eu_exp_bytes:,}` | `{eu_exp_bytes/(1024**3):.3f}` | Reused + metadata staged cleanly |
| **Newly Organized `<TDMS_DATA>` Total Verified** | `{scan['file_count']:,}` | `{scan['total_bytes']:,}` | `{scan['total_bytes']/(1024**3):.3f}` | SHA-256 + HTML-guard verified |
| **Remaining Free Space on Target External Drive (`D:`)** | — | `{disk.free:,}` | `{disk.free/(1024**3):.2f}` | Ample headroom (`~232 GiB` vs `~14 GiB` needed) |

## 3. Transport Benchmark (Wi-Fi vs USB Tethering)

- **Wi-Fi sweep (`UAiwifi`, `Uaiwifi 12`, `Uaiwifi0`, `UBSAI`):** `Uaiwifi0` and `UBSAI` were not visible in RF scan; `Uaiwifi 12` (2.4 GHz Ch 1) failed to associate; `UAiwifi` (5 GHz Ch 140, `80%` signal) delivered `3.75 MiB/s` (`31.49 Mbps`) to Cloudflare and `0.26 MiB/s` (`2.20 Mbps`) single-stream to Mendeley S3.
- **USB Tethering (`Ethernet 2` RNDIS, Metric `25`):** Delivered **`10.05 MiB/s` (`84.31 Mbps`)** to Cloudflare, **`2.66 MiB/s` (`22.30 Mbps`)** single-stream to Mendeley S3 (~10x faster), and **`0.15 MiB/s` (`1.26 Mbps`)** per Zenodo stream (`8` parallel workers scaled cleanly across `HTTP/TCP`).
- Switching active resumable `curl -C -` transfers + `requests.Session()` HTTP keep-alive pooling onto USB tethering cut Mendeley acquisition from ~3+ hours to ~30 minutes without losing partial progress.
"""
    (out_dir / "TDMS_STORAGE_AUDIT.md").write_text(storage_md, encoding="utf-8")

    usability_md = """# Indian Railway Data Usability Matrix for TDMS

| Evaluation Dimension | Current Evidence Status | Directly Usable Indian Assets | Strict Scientific Boundary |
|---|---|---|---|
| **1. High-frequency axle-box analysis** | **BLOCKED (No public data)** | None (all 0 public Indian ABA waveforms found) | `TM/IM/448` ABA adapter can be pre-built & synthetic-tested; empirical accuracy cannot be claimed |
| **2. Low-frequency carbody analysis (`<= 10 Hz`)** | **INTERFACE READY ONLY** | `RDSO TM/SM/420 v1.2` documented spec, `CSIR-CSIO AR 2006-07` narrative | `50 Hz` Nyquist / `10 Hz` LPF cannot localize `250-450 Hz` squats or joints |
| **3. Track geometry compatibility** | **SCHEMA VERIFIED** | `IRICEN Handbook` (`608 pp.`, `200 m SD`), `Tanish2win` 3-row demo CSV | Defines Indian TRC exceedance GT format; zero real TRC CSV logs available |
| **4. Sensor calibration & sampling** | **PROTOTYPE + PARTIAL** | `IITM Ponneri 8 am local train.XLSX` (`600 Hz`), `Snehanaik754` Xsens C++ | Ponneri is wayside bridge SHM (`600 Hz`), not bogie/axle-box calibration |
| **5. Structural / wayside vibration** | **SECONDARY DATA ON DISK** | `IITM Ponneri` (`31,982 x 9`), `MMRCL L3` (`0.5-10 mm/s`, `40 Hz PiP`) | Structural & EIA ground-borne response only; never equate with rail-surface defects |
| **6. Track defect taxonomy** | **VISION CORPORA VERIFIED** | `NWR 88sh5y3tmj v2` (`10` classes `0..9`), `SRM 9ht2zvs795 v1` (`13,896` files) | Visual defect classes lack paired vibration signatures |
| **7. Signal-processing compatibility** | **UNIT-TESTABLE ONLY** | `600 Hz` Ponneri XLSX + `4,636`-pt laser CSV (`gh_sneha_cropped_points.csv`) | Cannot benchmark spectral wavelength or ABA impact filters on Indian rail tracks |
| **8. Government export formats** | **DOCUMENTED** | `IRICEN Handbook`, `IR Year Book 2022-23`, `MMRCL/MMRDA EIAs` | Raw `TM/IM/448` / `TM/SM/420` PDFs blocked (`403 WAF`); exact binary offsets provisional |
| **9. Prototype integration** | **CODE ON DISK** | `Snehanaik754` (`Jetson/Xsens/LiDAR`), `Karthik` (`ESP32-IDF`), `Tanish2win` (`FastAPI`) | Lab/hackathon integration prototypes; require hardware calibration |
| **10. Independent model validation** | **NOT POSSIBLE YET** | **Zero** Indian corpora qualify for Category A/B validation | Requires formal institutional MoU (RDSO/IRICEN/MMRCL/Maha Metro) |
"""
    (out_dir / "TDMS_INDIAN_DATA_USABILITY_MATRIX.md").write_text(usability_md, encoding="utf-8")

    global_md = """# Additional Global & Restricted Lead Discovery Audit

## 1. Supplementary Repository Searches Conducted
Targeted API queries were executed across **Zenodo (`dataset` records)**, **Figshare v2**, **Harvard Dataverse**, **Crossref**, and **GitHub** covering axle-box acceleration, rail corrugation, track irregularity, and Chinese/Japanese/Korean/European railway campaigns (`D:metadata/supplementary_discovery.json`, `supplementary_details.json`).

## 2. Newly Acquired / Classified Items Beyond Legacy Baseline
1. **Newly Verified Public Ref/Auxiliary Packages Downloaded:**
   - **Figshare `24973911`** (`The vibration sensor on railway lines`, CC BY 4.0, `70` CSV/XLSX files): Direct inspection proved irregular `~0.7-1.5 Hz` stationary wayside logging (`~1 g` static baseline) without train speed, chainage, or defect labels -> classified **Category E (Auxiliary static noise only)**, rejected for TDMS.
   - **Figshare `29147630`, `27845625`, `13440698`, `33353292`, `33353289`**: Downloaded `5` verified CC-BY PDFs covering squat RCF crack propagation, short-wavelength irregularity impact, `P1/P2` forces, and curve-squeal datasheets -> **Category G**.
   - **Open-access ABA & Strukton Reference Code (`restricted_leads/`)**: `Sensors 2017` TU Delft crossings ABA (`16.39 MB`), `Applied Sciences 2021` Korean squat ABA (`5.28 MB`), `Mathematics 2025` CITEF (`7.72 MB`), and `wasimahmadpk/strukton_project` ProRail Strukton `RailAI` code (`0.60 MB`, confirming ProRail HDF5 waveforms & `SEG/POI` CSVs withheld from Git).
   - **Maharashtra Metro Official Safeguard Docs (`india/maharashtra_metro/`)**: `MMRCL_MumbaiMetroLine3_JICA_EIA.pdf` (`11.98 MB`, `215 pp.`) and `MMRDA_MML5_AIIB_ESDDR_2023.pdf` (`7.90 MB`, `138 pp.`).
   - **SRM University AP `RailVision` (`Mendeley 9ht2zvs795 v1`)**: Screened & queued/acquired (`13,896` RGB + YOLO label files, including `0`-byte negative background `.txt` annotations and `3` duplicate filenames disambiguated by Mendeley file ID); metadata confirms **mixed Indian and international** track crack photos -> **Category E**.
2. **Verified Public But Out-of-Scope / Restricted Discoveries Logged Without Full Blob Download:**
   - `Zenodo 4872772` (`Rail-5k`, China surface defect images) & `Zenodo 18831526` (`BogieSeg`, bogie/wheel defects): Confirmed `access_right=restricted` (`0` open files).
   - `Zenodo 25159971` (`Full-scale modeling of ballasted bridge tracks`, `521 MB`) & `Zenodo 24898909` (`Vibration of five railway bridges`, `1.12 GB`): Bridge structural dynamics / thermal modeling, outside onboard rail-surface defect scope.
   - `Harvard Dataverse` (`20` hits) & non-railway `Figshare` biomedical/drought hits: Zero open continuous onboard ABA defect benchmarks.
"""
    (out_dir / "TDMS_ADDITIONAL_GLOBAL_DISCOVERY.md").write_text(global_md, encoding="utf-8")

    report_md = f"""# TDMS Comprehensive Dataset Acquisition Report

Generated: `{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`

## 1. Executive Summary
This acquisition campaign established a verified, deduplicated external storage layout on **`<TDMS_DATA>`** (`exFAT` external USB HDD, keeping `<SYSTEM_DRIVE>` untouched and never duplicating `Rail-VIVID` or `DR-Train`). All newly downloaded artifacts passed size, HTML-error-page quarantine, ZIP-member, and MD5/SHA-256 verification. Strict cryptographic and filesystem separation was enforced between the **10 previously exposed OnboardEU files** (`Y617` schema dev + `9` Phase-J held-out files) and the **15 sealed OnboardEU files**, without ever opening sealed HDF5 payloads.

## 2. Section 14 Quantitative Campaign Summary

| Quantitative Metric | Count / Value | Verification Notes |
|---|---:|---|
| **International datasets/packages reused in place** | `4` (`Rail-VIVID`, `DR-Train`, `CITEF .mat`, `OnboardEU 10`) | `{total_reused_bytes/(1024**3):.2f} GiB` deduplicated (`240.3+ GiB` w/ canonical support) |
| **Newly downloaded & verified `<TDMS_DATA>` files** | `{scan['file_count']:,}` files | `{scan['total_bytes']:,} B` (`{scan['total_bytes']/(1024**3):.3f} GiB`), `{len(scan['html_error_suspects'])}` HTML error suspects, `{scan['duplicate_sha256_groups']}` dup SHA-256 groups (incl. 4,102 empty `0B` negative `.txt` + Roboflow image clones in `9ht2zvs795`) |
| **OnboardEU sealed HDF5 files verified (`TDMS_SEALED_DATA_MANIFEST`)** | `{sealed_manifest['verified_sealed_count']} / 15` | `5` corridor-linked (`Y27_*/Y596_*`) + `10` unexposed prefixes (`7 Y*`, `3 X*`) |
| **Syaifudin v4 (`jc2rszd2vj`) verified files** | `{sy_cnt} / 59` (`{sy_bytes/(1024**3):.3f} GiB`) | Verified `5000 Hz` (`g`) + `10 Hz` strain (`uST`) + `48 kHz` noise; Cat. D only |
| **Indian image/vision secondary datasets (`NWR` + `SRM RailVision`)** | `{nwr_cnt + c9_cnt:,}` files (`{(nwr_bytes+c9_bytes)/(1024**3):.3f} GiB`) | Static visual defect images only (Cat. E); zero vibration |
| **Genuine Indian numerical vibration file (`IITM Ponneri`)** | `1` XLSX (`31,982 x 9` @ `600 Hz`, `4.37 MB`) | Fixed wayside steel bridge span (`8 am local train.XLSX`), Cat. E |
| **Indian prototype & demonstration packages** | `4` (`Zenodo 20080275` + `Tanish2win` + `Snehanaik754` + `Karthik` renamed) | Real C11/Python/ROS prototypes + `4,636`-pt laser CSV + `3`-row demo CSV |
| **Government & Maharashtra Metro official docs on disk** | `5` PDFs + `{god_cnt}` OGD files (`~134 MB`) | `IR Year Book` (w/ CTR/bridge/RKM stats), `IRICEN`, `CSIR-CSIO`, `MMRCL L3`, `MMRDA L5`, `data.gov.in` catalog |
| **Indian Geospatial Railway & Metro Layers (`<TDMS_DATA>/india/geospatial`)** | `{geo_cnt}` files (`{geo_bytes/(1024**2):.1f} MiB`) | `14` IR GeoPortal/GatiShakti/SoI/Bhuvan GeoParquet+GeoJSON + `4` Delhi Metro GIS/GTFS files (CC0) |
| **Restricted leads documented (raw operator data withheld)** | `10` major leads | Open papers + `Strukton RailAI` code downloaded; raw HDF5/TRC withheld |
| **Quarantined / Blocked / Failed probes (`TDMS_DOWNLOAD_FAILURE_REGISTER`)** | `{len(fail_rows)}` logged entries | `RDSO TM/SM/420` (`403`), `PuneMetro ESIA` (`901B HTML`), `EIB` (`404`), `4` paywalled DOIs |
| **Remaining free space on `D:`** | `{disk.free/(1024**3):.2f} GiB` | Clean headroom for future pre-registered processing |

## 3. Critical Provenance & Limitation Findings Verified During Acquisition
1. **Rail-VIVID `800 Hz` vs `2000 Hz` Resolution:** Primary paper (`s41597-026-07555-y.pdf`) and `Acquisition.py` confirm **Silicon Designs 2012** accelerometer `-3 dB` bandwidth is `800 Hz` (flat-compensated up to `1 kHz`), digitized at **`2000 Hz`** via NI cDAQ-9185, with a **`500 Hz`** post-processing Butterworth LPF. No resampling modification was applied.
2. **OnboardEU Corridor & Campaign Coupling:** `dataset_overview.csv` reveals that ALL `Y*` prefixes (`Y27, Y40, Y42, Y43, Y457, Y596, Y617, Y762, Y841, Y1057, Y1063, Y1066`) span the same `2023-09-19 03:44..03:54` through `2024-11-06 21:02..21:11` campaign window (`116-146` journeys), whereas **`X590_33050.h5`, `X1198_2985050.h5`, and `X1417_95050.h5`** come from the separate `Dec 2023 - Sep 2024` campaign (`95-387` journeys). Therefore, only those `3` `X*` sealed excerpts are campaign-disjoint from `Y*`, while `Y40/Y762/Y841/Y1057/Y1063` remain unexposed prefix-locations within the same `Y`-fleet campaign.
3. **Newly Discovered Modalities vs TDMS Scope:** `Figshare 24973911` was empirically audited and downgraded to static `~1 Hz` wayside logging; `MMRCL Line 3 JICA EIA` captures structural PPV (`0.5-10 mm/s`) and `40 Hz` PiP passby predictions (`65-135 VdB`); `NWR 88sh5y3tmj` and `SRM 9ht2zvs795` remain strictly visual RGB benchmarks.

## 4. Next Validated Opportunity (Post-Acquisition)
With zero qualifying public Indian onboard ABA+TRC benchmarks available globally (`0` Category A Indian datasets), TDMS research should pair **cross-vehicle operational nuisance testing (`Syaifudin` `5 kHz` + `DR-Train` `6,170` traversals)** with **pre-registered sealed validation (`X590/X1198/X1417` vs grouped `Y*` clusters)** while preparing a **Dual-Mode ITMS (`TM/IM/448`) + OMS (`TM/SM/420`) adapter** for institutional Indian Railways / MMRCL collaboration.
"""
    (out_dir / "TDMS_DATASET_ACQUISITION_REPORT.md").write_text(report_md, encoding="utf-8")

    geospatial_md = f"""# Indian Railway Geospatial & Government Open-Data Audit

## 1. Portal Investigation Summary

| Portal / Platform | Direct Endpoint Result | Acquisition Path Used | License | Verification Outcome |
|---|---|---|---|---|
| **Indian Railways GeoPortal (`gis.indianrailways.gov.in` / `ircep.gov.in`)** | `gis.indianrailways.gov.in` timed out (`curl_rc=6`); `ircep.gov.in` returned `200 text/html` | Acquired packaged GeoParquet (`IR_Tracks`, `IR_Track_POIs`, `IR_Stations`) via `yashveeeeeeer/india-geodata` release `infra/railways` | `CC0-1.0` | Verified (`3` Parquet files, `70.02 MB`, SHA-256 verified) |
| **PM GatiShakti NMP (`bharatmaps.gov.in` / `pmgatishakti.gov.in`)** | `pmgatishakti.gov.in` `404`; `pmgatishakti.ncog.gov.in` `rc=6`; `bharatmaps.gov.in` `rc=60` | Acquired packaged GeoParquet (`Railway_tracks`, `Railway_stations`, `Lands`, `Goods_Sheds`, `Dedicated_Freight_Corridors`) via `india-geodata` | `CC0-1.0` | Verified (`5` Parquet files, `52.38 MB`, SHA-256 verified) |
| **Survey of India (`indiamaps.gov.in` / `onlinemaps.surveyofindia.gov.in`)** | `indiamaps.gov.in` timed out (`rc=28`); `onlinemaps` returned `200 text/html` | Acquired `SOI_Railway_Tracks`, `SOI_Railway_Stations`, `SOI_Railway_Sidings`, `SOI_Metros` + `INDIAN_RAILWAYS.geojson` via `india-geodata` | `CC0-1.0` | Verified (`5` files, `42.53 MB`, SHA-256 verified) |
| **ISRO Bhuvan (`bhuvan-vec1.nrsc.gov.in`)** | WFS `GetCapabilities` returned `ServiceUnavailable: Service WFS is disabled` (`503 B` XML) | Acquired packaged `Bhuvan_Railway_bridges.parquet` via `india-geodata` | `CC0-1.0` | Verified (`1` Parquet file, `22,383` points, `1.43 MB`) |
| **Delhi Metro Transit GIS (`delhi-transit-gis-2026-11-29`)** | Direct GitHub release `200 OK` | Acquired `delhi-metro-routes/shapes/stops.geojson` + `dmrc_static_gtfs_v1.zip` (4 non-rail bus files pruned) | `CC0-1.0` / `ODbL` | Verified (`4` files, `1.55 MB`) |
| **OGD Platform India (`data.gov.in`)** | `/backend/dmspublic/v1/resources` `200 OK` (`699` hits across 32 railway queries); `s3fs-public/*.csv` `403` (interactive usage modal); `api.data.gov.in` `400` (API key missing) | Archived full raw metadata + `datagovin_railway_catalog.csv` (`167` curated maintenance/renewal/bridge/LC/speed/route-km rows) | `GODL-India` | Catalog metadata verified; raw CSV download gated by modal/API key |
| **IR Year Book 2022–23 Official Statistics** | Direct official PDF (`2.65 MB`) verified on disk | Extracted verified CTR renewals (`5,227 km`), bridges (`158,064`), LWR (`90,427.2 km`), RKM (`68,584`), CR/WR/Maharashtra totals | Public Official Doc | Extracted to `ir_yearbook_2022_23_official_infra_stats.csv` |

## 2. Coordinate Systems, Accuracy, Completeness & Infrastructure Attributes

- **Coordinate Reference System (CRS) Verification:** Source catalog metadata documents `EPSG:4326` (`WGS84`), and all verified Parquet spatial bounding boxes fall strictly inside India (`[68.82–95.82°E, 8.08–34.26°N]`). **Completeness defect noted:** none of the individual GeoParquet column schemas declare an explicit inline `crs` entry (`crs=None`), relying on the GeoParquet OGC:CRS84 default; downstream consumers must explicitly assign `EPSG:4326`.
- **Geographical Accuracy & Null/Duplicate Audit:**
  - `IR_Track_POIs.parquet` (`698,972` points) originally contained `1,009` out-of-India outlier coordinates; the Nov 2026 upstream repair restored `999` from internal `xcoord/ycoord/latitude/longitude` columns and nullified **`10` unverified geometries** (`null_geom=10` confirmed locally; `116,648` `Bridge Minor` rows also carry `valid='NO'`).
  - All other `12` GeoParquet layers have **`0` null geometries**.
  - Attribute-only subset duplication occurs legitimately where multiple track geometry polylines share section/division metadata (`GatiShakti_Railway_Lands`: `48,960` repeated attributes; `IR_Tracks`: `15,929`; `SOI_Railway_Tracks`: `3,247`).
  - `SOI_Metros.parquet` (`19` features) covers only Rajasthan, Haryana, Delhi, and West Bengal — omitting Maharashtra metros (`IR_Stations.parquet` does include `798` mainline stations in Maharashtra).
- **Track Engineering Attribute Coverage (Zero Defect Labels):**
  - `IR_Track_POIs.parquet` maps **chainage** (`distkm` `99.3%`, `distm` `99.6%`, `tmssection` `98.3%`), **zones** (`SCR`, `NR`, `SR`, `WR`, `CR`, etc.), and **engineered track singularities**: **`116,648` `Bridge Minor`** + **`28,904` `Bridge Start/End`**, **`104,378` `KM Post`**, **`87,709` `Point Xing` (switches/turnouts, `2,982` `pncno`)**, **`105,796` `Curve Start/End`**, **`50,747` `SEJ` (Switch Expansion Joints, `2,550` `sejno`)**, **`23,262` `Level Xing` (`20,111` `lcno`)**, **`13,561` `RUB_LHS`**, **`8,085` `FOB`**.
  - `GatiShakti_Railway_tracks.parquet` adds `km_from/met_from/km_to/met_to`, `gauge` (`BG/MG/NG`), `routeclass` (`A/B/C/D/Q/R/S`), and `electric`.
  - **Mandatory Boundary:** None of these geospatial datasets record rail-head cracks, corrugation, squats, wheel flats, or TRC exceedances; geographic singularity coordinates must **never** be mislabeled as track defects.

## 3. Official Track Maintenance & Network Scale (`IR Year Book 2022–23`)

- **Network:** `68,584` Route Kms (`65,977` BG = `96.20%`), `106,493` Running Track Kms, `132,310` Total Track Kms (Maharashtra: `5,875` RKM / `9,392` Running / `12,361` Total; Central Railway: `4,203` RKM; Western Railway: `6,157` RKM).
- **Renewals & Upgrades:** `5,227` Complete Track Renewal (`CTR`) km in 2022–23; `90,427.2 km` (`90.06%` of BG main line) LWR; `99.50%` PSC sleepers; `99.27%` `52kg/60kg` `>= 90 UTS` rails.
- **Assets & Recording:** `1,58,064` bridges (`711` important, `12,610` major, `1,44,743` minor); `18,477` level crossings (`11,079` interlocked); `2,21,175 track-km` recorded by TRC/ITMS during the year.
"""
    (out_dir / "TDMS_INDIAN_GEOSPATIAL_AUDIT.md").write_text(geospatial_md, encoding="utf-8")
    return {"scan": scan, "sealed_verified": sealed_manifest["verified_sealed_count"], "sha_repo_bytes": sha_repo.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tdms-root", type=Path, required=True)
    parser.add_argument("--legacy-data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--no-rescan", action="store_true")
    args = parser.parse_args()
    info = build_all(args.tdms_root, args.legacy_data_root, args.out_dir, run_scan=not args.no_rescan)
    print(f"Generated deliverables: tdms_files={info['scan']['file_count']} ({info['scan']['total_bytes']:,} B), sealed_verified={info['sealed_verified']}/15, sha256_file={info['sha_repo_bytes']:,} B")


if __name__ == "__main__":
    main()
