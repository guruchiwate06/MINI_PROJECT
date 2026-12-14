#!/usr/bin/env python3
"""Verify completeness, integrity, and public path hygiene of research/independent_railway_validation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
CONFIGS = ROOT / "configs"

REQUIRED_DELIVERABLES = [
    "EXISTING_RESEARCH_AND_DATA_GAP.md",
    "GLOBAL_SEARCH_PROTOCOL.md",
    "GLOBAL_DATASET_DISCOVERY_REGISTER.csv",
    "ONBOARDEU_DEEP_INVESTIGATION.md",
    "DR_TRAIN_RECONSTRUCTION_INVESTIGATION.md",
    "DATASET_ADMISSION_MATRIX.csv",
    "DATASET_REJECTION_REGISTER.md",
    "EXTERNAL_GROUND_TRUTH_RECONSTRUCTION.md",
    "PHYSICAL_SITE_PROVENANCE_REGISTER.csv",
    "SPATIAL_REGISTRATION_AUDIT.md",
    "PUBLIC_DATA_ACCESS_AND_LICENSE_AUDIT.md",
    "DATA_ACQUISITION_MANIFEST.json",
    "EXTERNAL_DATA_QUALITY_REPORT.md",
    "SENSOR_COMPATIBILITY_MATRIX.csv",
    "SENSOR_COMPATIBILITY_MATRIX.md",
    "HISTORICAL_LEAKAGE_REAUDIT.md",
    "MATCHED_BASELINE_COMPARISON.md",
    "SEED_COLLAPSED_BENCHMARK_RESULTS.csv",
    "PAIRED_SITE_LEVEL_STATISTICAL_AUDIT.md",
    "FROZEN_EXTERNAL_VALIDATION_PROTOCOL.md",
    "EXTERNAL_TEST_EXPOSURE_REGISTER.md",
    "EXTERNAL_VALIDATION_RESULTS.md",
    "EXTERNAL_VALIDATION_LIMITATIONS.md",
    "IEEE_PUBLICATION_IMPACT_ASSESSMENT.md",
    "FINAL_INDEPENDENT_VALIDATION_VERDICT.md",
    "INDIAN_RAILWAY_SOURCES_REGISTER.csv",
    "INDIAN_RAILWAY_DATASET_DISCOVERY.md",
    "INDIAN_TDMS_DATA_INTERFACE_SPEC.md",
    "TDMS_DATASET_ACQUISITION_REPORT.md",
    "TDMS_DATASET_MASTER_REGISTER.csv",
    "TDMS_DATASET_MANIFEST.json",
    "TDMS_DATASET_CHECKSUMS.sha256",
    "TDMS_STORAGE_AUDIT.md",
    "TDMS_EXTERNAL_EXPOSURE_REGISTER.csv",
    "TDMS_SEALED_DATA_MANIFEST.json",
    "TDMS_DOWNLOAD_FAILURE_REGISTER.csv",
    "TDMS_INDIAN_DATA_INVENTORY.csv",
    "TDMS_INDIAN_DATA_USABILITY_MATRIX.md",
    "TDMS_GOVERNMENT_SPECIFICATION_REGISTER.csv",
    "TDMS_RESTRICTED_DATA_REGISTER.csv",
    "TDMS_ADDITIONAL_GLOBAL_DISCOVERY.md",
    "TDMS_INDIAN_GEOSPATIAL_AUDIT.md",
    "DRAFT_GOVERNMENT_DATA_REQUEST.md",
]

REQUIRED_EVIDENCE = [
    "historical_audit_summary.json",
    "onboardeu_sample_inspection.json",
    "external_candidates_byte_inspection.json",
    "phase_fh_metadata_audit.json",
    "external_freeze_dev_check.json",
    "onboardeu_tierb_qc.json",
    "external_validation_results.json",
    "external_validation_by_site.csv",
    "indian_discovery_summary.json",
    "indian_search_screened.json",
]

PRIVATE_PATH_MARKERS = ("C:/Users/", "C:\\Users\\", "D:/Mini-Project", "D:\\Mini-Project", "E:/Mini-Project", "E:\\Mini-Project")


def main() -> None:
    missing_docs = [f for f in REQUIRED_DELIVERABLES if not (ROOT / f).exists() or (ROOT / f).stat().st_size == 0]
    missing_ev = [f for f in REQUIRED_EVIDENCE if not (EVIDENCE / f).exists() or (EVIDENCE / f).stat().st_size == 0]
    if missing_docs:
        print("MISSING DELIVERABLES:", missing_docs, file=sys.stderr)
        sys.exit(1)
    if missing_ev:
        print("MISSING EVIDENCE:", missing_ev, file=sys.stderr)
        sys.exit(1)

    # Privacy / machine-path hygiene check across public .md/.csv/.json outputs (excluding scripts/)
    path_leaks = []
    for p in list(ROOT.glob("*.md")) + list(ROOT.glob("*.csv")) + list(ROOT.glob("*.json")) + list(ROOT.glob("*.sha256")) + list(EVIDENCE.glob("*")) + list(CONFIGS.glob("*")):
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in PRIVATE_PATH_MARKERS:
            if m in txt:
                path_leaks.append((p.name, m))
    if path_leaks:
        print("PRIVATE MACHINE PATH LEAKS:", path_leaks, file=sys.stderr)
        sys.exit(1)

    res = json.loads((EVIDENCE / "external_validation_results.json").read_text(encoding="utf-8"))
    if res.get("heldout_site_count", 0) < 1:
        print("Invalid external_validation_results.json", file=sys.stderr)
        sys.exit(1)
    print(f"VERIFIED {len(REQUIRED_DELIVERABLES)} deliverables + {len(REQUIRED_EVIDENCE)} evidence artifacts cleanly.")


if __name__ == "__main__":
    main()
