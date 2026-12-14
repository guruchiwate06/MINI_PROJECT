#!/usr/bin/env python3
"""
Build the structured Indian Railway Dataset Discovery registers and idempotently
extend GLOBAL_DATASET_DISCOVERY_REGISTER.csv, DATASET_ADMISSION_MATRIX.csv,
DATA_ACQUISITION_MANIFEST.json, and evidence/indian_discovery_summary.json.

Strict rules:
- Only records verified public artifacts, exact HTTP codes, and verified SHA-256 digests.
- Never writes local machine drive paths (C:/Users, E:/Mini-Project) into public outputs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"

INDIAN_SOURCES = [
    {
        "source_id": "IN_IR_YEARBOOK_ITMS",
        "institution": "Indian Railways / RDSO",
        "title": "Indian Railways Year Book 2022-23 (ITMS & TRC Documentation)",
        "category": "Official Specification & Report",
        "access_url": "https://nfr.indianrailways.gov.in/railwayboard/uploads/directorate/stat_econ/2024/Year%20Book%202022-23%20English.pdf",
        "http_status": "200 OK (downloaded 2,652,056 B, 184 pp.)",
        "modalities": "ITMS specs: track geometry, rail profile/wear, axle-box + coach-floor accel, LiDAR, line-scan video",
        "sampling_or_spacing": "Documented only (no raw telemetry download)",
        "defect_gt_status": "Reports 2,21,175 km TRC recording & TL-90 (~47,000 track km); zero public raw waveform or defect coordinates",
        "tdms_compatibility": "Target deployment domain (requires TM/IM/448 ITMS raw access)",
        "tier": "Tier E",
        "verdict": "REJECT_DOCUMENTATION_ONLY_NO_RAW_DATA",
        "sha256_verified": "9d20bf25ddb1e38f4c4826a01d536821e5e5b28cad680924d44d3d49e264e3df",
    },
    {
        "source_id": "IN_IRICEN_HANDBOOK_TRC",
        "institution": "IRICEN Pune (Indian Railways)",
        "title": "Handbook for Track Maintenance (Track Recording Car Parameters & Exceedances)",
        "category": "Official Engineering Manual",
        "access_url": "https://iricen.gov.in/iricen/books_jquery/Handbook%20for%20Track%20maintenance%20web%20version1.pdf",
        "http_status": "200 OK (downloaded 14,434,530 B, 608 pp.)",
        "modalities": "TRC geometry: unevenness (L/R), twist, alignment (3.6/7.2/9 m chord versines), gauge, cross-level, peak exceedances",
        "sampling_or_spacing": "200 m SD block summaries & point exceedance reports (manual only; /Publications & /Download HTTP 404)",
        "defect_gt_status": "Defines official TRC geometry GT schema; zero public CSV/MAT exceedance logs",
        "tdms_compatibility": "Defines reference TRC label schema for Indian corridor validation",
        "tier": "Tier E",
        "verdict": "REJECT_HANDBOOK_ONLY_NO_PUBLIC_LOGS",
        "sha256_verified": "1aa224cea09b1f3897721c5e01e1d1df8a88ec424ba687896fdeab61890641b9",
    },
    {
        "source_id": "IN_RDSO_TM_SM_420_GPS_OMS",
        "institution": "RDSO Lucknow",
        "title": "RDSO Specification TM/SM/420 v1.2 (2023): GPS-based Oscillation Monitoring System (OMS)",
        "category": "Official Sensor Export Specification",
        "access_url": "https://rdso.indianrailways.gov.in/uploads/final%20e%20off%202023%20GPS%20oms.pdf",
        "http_status": "403 WAF on CLI curl; cross-verified via web search",
        "modalities": "Carbody triaxial accel, GPS lat/lon + chainage, infrastructure event markers, Green/Yellow/Red thresholds (<0.19g / 0.20-0.29g / >0.30g)",
        "sampling_or_spacing": "1000 Hz internal DAQ -> 10 ms (100 Hz) logged after <=10 Hz LPF; Annexure G/H/I CSV",
        "defect_gt_status": "Export format specification only; zero public journey exports",
        "tdms_compatibility": "Carbody ride-quality (<=10 Hz LPF) only; cannot validate high-frequency axle-box TDMS without un-filtered ABA",
        "tier": "Tier E",
        "verdict": "REJECT_SPEC_ONLY_NO_PUBLIC_JOURNEYS",
        "sha256_verified": "",
    },
    {
        "source_id": "IN_CSIR_CSIO_OMS_AR2006",
        "institution": "CSIR-CSIO Chandigarh & RDSO",
        "title": "CSIR-CSIO Annual Report 2006-07: Portable Oscillation Monitoring System Field Trials",
        "category": "Government Research Report",
        "access_url": "https://www.csio.res.in/upload/annualreport/CSIO%20AR%202006-07.pdf",
        "http_status": "200 OK (downloaded 95,425,943 B)",
        "modalities": "Portable 89C52-based up to 1g triaxial carbody accel + track distance (Kalka-Ambala, Ambala-Jalandhar)",
        "sampling_or_spacing": "Carbody oscillation summary report only",
        "defect_gt_status": "Narrative trial report only; raw trial files never published",
        "tdms_compatibility": "Historical Indian OMS provenance; no downloadable waveform or GT",
        "tier": "Tier E",
        "verdict": "REJECT_REPORT_ONLY_NO_RAW_FILES",
        "sha256_verified": "19db89fa8d08527214830cbf1be348771d1805f646577282d674066ccc5c2cf5",
    },
    {
        "source_id": "IN_IITM_PONNERI_BRIDGE_2019",
        "institution": "IIT Madras",
        "title": "Ponneri Steel Plate-Girder Railway Bridge SHM (Frontiers 2019 + Mendeley hh52mhtndg.2)",
        "category": "Peer-Reviewed Wayside Bridge SHM",
        "access_url": "https://data.mendeley.com/datasets/hh52mhtndg/2",
        "http_status": "PDF 200 OK (10,735,578 B, 14 pp.); Mendeley API 200 OK; file download 403 WAF",
        "modalities": "16 stationary strain gauges + 8 stationary wayside accelerometers on 18.3 m Span 1 (HBM QuantumX @ 600 Hz, 31 trains)",
        "sampling_or_spacing": "600 Hz fixed wayside bridge SHM (NOT onboard ABA); data on corresponding-author request",
        "defect_gt_status": "Before/after ~40 loose bridge rivet repair on 1 bridge span; zero running-track surface/geometry GT",
        "tdms_compatibility": "Mismatch: stationary bridge SHM, no chainage/speed, gated Mendeley access",
        "tier": "Tier E",
        "verdict": "REJECT_WAYSIDE_BRIDGE_SHM_AND_GATED",
        "sha256_verified": "9a6dd5a23fda21579356e58e76213affd3e3479e28f1839862c02336512e0393",
    },
    {
        "source_id": "IN_NWR_RAIL_DEFECT_IMAGES",
        "institution": "North Western Railway / Academic Contributors",
        "title": "NWR Annotated Railway Track Defect Image Dataset (Mendeley 88sh5y3tmj.2)",
        "category": "Vision Image Dataset",
        "access_url": "https://data.mendeley.com/datasets/88sh5y3tmj/2",
        "http_status": "Mendeley API 200 OK; 479.8 MB image corpus",
        "modalities": "7,585 RGB photographs (YOLOv8 bounding boxes/annotations)",
        "sampling_or_spacing": "Static trackside photographs; zero time-series signals",
        "defect_gt_status": "Visual image labels only; zero acceleration, speed, or chainage",
        "tdms_compatibility": "Not usable for TDMS vibration model validation",
        "tier": "Tier E",
        "verdict": "REJECT_VISION_ONLY_ZERO_VIBRATION",
        "sha256_verified": "",
    },
    {
        "source_id": "IN_IITK_STUTTGART_KUMAWAT_2021",
        "institution": "IIT Kanpur & University of Stuttgart",
        "title": "Kumawat et al. (2021): The Influence of Local Irregularities on Vehicle-Track Interaction",
        "category": "Analytical Modelling Paper",
        "access_url": "https://doi.org/10.1007/978-3-030-77234-5_20",
        "http_status": "200 OK (downloaded 574,675 B, 12 pp.)",
        "modalities": "Euler-Bernoulli beam on Pasternak viscoelastic foundation analytical formulas (no attached dataset)",
        "sampling_or_spacing": "Continuous analytical simulation (p. 2 & p. 10 state 1:87 lab/field data at IEV Stuttgart still in process)",
        "defect_gt_status": "Synthetic mud-spot stiffness/height dip in model equations only",
        "tdms_compatibility": "Theory paper only; zero Indian or field measurements attached",
        "tier": "Tier E",
        "verdict": "REJECT_ANALYTICAL_SIMULATION_ONLY",
        "sha256_verified": "ee4d4a65274012d64fdea3241e27ee8c2a9cafa8da4c52ddc3c40d190a6e7f6c",
    },
    {
        "source_id": "IN_IITR_NARAYANAN_2026",
        "institution": "IIT Roorkee",
        "title": "Narayanan et al. (2026) J. Vib. Eng. Technol. (10.1007/s42417-026-02910-0 / 02867-0)",
        "category": "Closed-Access Academic Paper",
        "access_url": "https://doi.org/10.1007/s42417-026-02910-0",
        "http_status": "OpenAlex verified is_oa=False",
        "modalities": "Academic vibration modeling / analysis (closed publisher access)",
        "sampling_or_spacing": "No companion Zenodo/Figshare/Dataverse archive found",
        "defect_gt_status": "None publicly accessible",
        "tdms_compatibility": "Inaccessible without paywall / institutional dataset",
        "tier": "Tier E",
        "verdict": "REJECT_CLOSED_ACCESS_NO_PUBLIC_DATA",
        "sha256_verified": "",
    },
    {
        "source_id": "IN_RDSO_LATHE_GAUTAM_2019",
        "institution": "RDSO Lucknow",
        "title": "Lathe & Gautam (2019) IEEE Sensors J.: Railway Track Monitoring (10.1109/jsen.2019.2942317)",
        "category": "Closed-Access Academic Paper",
        "access_url": "https://doi.org/10.1109/jsen.2019.2942317",
        "http_status": "OpenAlex verified is_oa=False",
        "modalities": "Sensor methodology paper (paywalled)",
        "sampling_or_spacing": "No companion open dataset",
        "defect_gt_status": "None publicly accessible",
        "tdms_compatibility": "No public waveform files",
        "tier": "Tier E",
        "verdict": "REJECT_CLOSED_ACCESS_NO_PUBLIC_DATA",
        "sha256_verified": "",
    },
    {
        "source_id": "IN_NITJ_LHB_2023",
        "institution": "NIT Jalandhar",
        "title": "Nitish et al. (2023) J. Eng. Res.: LHB Coach Track Response (10.1016/j.jer.2023.08.017)",
        "category": "Publisher-Blocked / Simulation Paper",
        "access_url": "https://doi.org/10.1016/j.jer.2023.08.017",
        "http_status": "HTTP 403 on ScienceDirect PDF endpoint",
        "modalities": "LHB coach dynamic response analysis (no companion public dataset in Zenodo/Mendeley/Figshare)",
        "sampling_or_spacing": "No public raw HDF5/CSV/MAT measurements",
        "defect_gt_status": "None publicly accessible",
        "tdms_compatibility": "No downloadable Indian onboard dataset",
        "tier": "Tier E",
        "verdict": "REJECT_PUBLISHER_403_AND_NO_DATASET",
        "sha256_verified": "",
    },
    {
        "source_id": "IN_CHELLASWAMY_2018",
        "institution": "Rajalakshmi Inst. / Saveetha / Sriram Engg. (Chennai)",
        "title": "Chellaswamy et al. (2018) Meas. Sci. Technol.: Track Condition via Accel (10.1088/1361-6501/aabe48)",
        "category": "Paywalled Abstract/Metadata Landing",
        "access_url": "https://doi.org/10.1088/1361-6501/aabe48",
        "http_status": "HTML landing page 200 OK (183,662 B); full PDF requires IOP subscription",
        "modalities": "Research paper metadata only; no public supplementary data repository linked",
        "sampling_or_spacing": "No public raw measurements",
        "defect_gt_status": "None publicly accessible",
        "tdms_compatibility": "No downloadable dataset",
        "tier": "Tier E",
        "verdict": "REJECT_CLOSED_ACCESS_NO_PUBLIC_DATA",
        "sha256_verified": "36cc1f041e7f91f0000d2b0e64930cf910a281d53b2c47652c0fede5765e0a8d",
    },
    {
        "source_id": "IN_ZENODO_20080275_STUDENT_ITMS",
        "institution": "Indian Student Project (Zenodo 20080275)",
        "title": "Indigenous Integrated Track Monitoring System Using ESP32 (762 mm narrow-gauge 10 m model)",
        "category": "Conference / Project PDF Only",
        "access_url": "https://zenodo.org/records/20080275",
        "http_status": "200 OK (364,113 B PDF)",
        "modalities": "Student ESP32+MPU6050 threshold alert concept (V_mag > 2.5 g, |theta| > 15 deg)",
        "sampling_or_spacing": "8 pp. project PDF only; zero attached CSV/MAT data",
        "defect_gt_status": "No field railway measurements or verified defects",
        "tdms_compatibility": "Not a field dataset",
        "tier": "Tier E",
        "verdict": "REJECT_STUDENT_PROTOTYPE_PDF_ONLY",
        "sha256_verified": "c439375b91c4675049b7c0fc6fff0d41d7e0308ac1f4ec60f73af47a5ea47b4d",
    },
    {
        "source_id": "IN_GH_TANISH2WIN_ITMS_IRIS",
        "institution": "GitHub (SIH Prototype: Tanish2win/ITMS-IRIS-Rail-Track-Monitor)",
        "title": "ITMS-IRIS Rail Track Monitor (SIH 2025 Software Prototype)",
        "category": "Open-Source Hardware/UI Prototype",
        "access_url": "https://github.com/Tanish2win/ITMS-IRIS-Rail-Track-Monitor",
        "http_status": "200 OK (inspected README, SYSTEM_DESIGN.md, sample_track_data.csv = 204 B)",
        "modalities": "System design targets RDSO TM/IM/448 Rev. 1:2023 (25 cm interval, 0-200 km/h); sample CSV has 3 synthetic rows only",
        "sampling_or_spacing": "3 illustrative CSV rows (123.0-123.5 m, gauge 1670-1671 mm); zero real field vibration",
        "defect_gt_status": "Synthetic 3-row demo CSV only",
        "tdms_compatibility": "Useful specification cross-reference for TM/IM/448; not validation data",
        "tier": "Tier E",
        "verdict": "REJECT_SYNTHETIC_DEMO_CSV_ONLY",
        "sha256_verified": "fbaa07536c0fb544d2e21605b231a8c56df4b2917b360fc1b5e35011956d99ff",
    },
    {
        "source_id": "IN_GH_SNEHANAIK_SIH2025",
        "institution": "GitHub (SIH 2025: Snehanaik-754/Indigenous-Integrated-Track-Monitoring-System-SIH2025-)",
        "title": "Indigenous ITMS SIH 2025 (Jetson + Xsens MTi-710 + Laser Profile Code)",
        "category": "Open-Source Prototype Repository",
        "access_url": "https://github.com/Snehanaik-754/Indigenous-Integrated-Track-Monitoring-System-SIH2025-",
        "http_status": "200 OK (inspected cropped_points.csv = 54,463 B, track_accel_pipeline.py = 9,762 B)",
        "modalities": "Static 2D rail-head laser profile (X_mm, Y_mm) sample + ZMQ IMU script",
        "sampling_or_spacing": "No real recorded IMU/acceleration runs or Indian track chainage",
        "defect_gt_status": "Zero field track defect surveys",
        "tdms_compatibility": "Software prototype only",
        "tier": "Tier E",
        "verdict": "REJECT_PROTOTYPE_CODE_NO_FIELD_ACCEL",
        "sha256_verified": "216cd1b0f25abad04ebdcf2a01e2630de167ec5fd0e12e8af33dfd4523aadda9",
    },
    {
        "source_id": "IN_GH_KARTHIKEYA_TROLLEY",
        "institution": "GitHub (karthikeyaburra/Smart-track-trolley)",
        "title": "Smart Track Trolley ESP32-IDF Firmware (MPU6050 + ADS1115 + Rotary Encoder)",
        "category": "Embedded Firmware Repository",
        "access_url": "https://github.com/karthikeyaburra/Smart-track-trolley",
        "http_status": "200 OK (inspected README & file tree)",
        "modalities": "C11 ESP-IDF firmware (100 Hz MPU6050 + 0-25 mm KTR gauge probe + 500 m checkpoints to Firebase)",
        "sampling_or_spacing": "Firmware code only; zero sample CSV/BIN recordings",
        "defect_gt_status": "None published",
        "tdms_compatibility": "No data files",
        "tier": "Tier E",
        "verdict": "REJECT_FIRMWARE_ONLY_ZERO_DATA",
        "sha256_verified": "94c4bd4e337fb1c964fcce41301cdd1bd43aaaca2e16384bb9134d03fc762ee4",
    },
    {
        "source_id": "IN_DATAMEET_RAILWAYS",
        "institution": "DataMeet India (GitHub)",
        "title": "datameet/railways (Indian Railways Timetables, Stations & Route JSONs)",
        "category": "Operational GIS / Timetable Corpus",
        "access_url": "https://github.com/datameet/railways",
        "http_status": "200 OK (inspected repo & tree metadata)",
        "modalities": "schedules.json (82.17 MB), stations.json (1.86 MB), trains.json (14.77 MB)",
        "sampling_or_spacing": "Station graph & passenger schedules only",
        "defect_gt_status": "Zero track geometry, vibration, or physical defects",
        "tdms_compatibility": "Non-engineering metadata only",
        "tier": "Tier E",
        "verdict": "REJECT_TIMETABLE_GIS_NO_ENGINEERING_SIGNALS",
        "sha256_verified": "9e4d9a466266a6f7ac83006b9c4effdafd03b13dca894884f4d3b1000930839d",
    },
    {
        "source_id": "IN_KAGGLE_FAILURE_100K",
        "institution": "Kaggle (shambhurajejagadale)",
        "title": "Indian Railway Failure Detection & Maintenance 100K",
        "category": "Gated Tabular Synthetic/Ops Dataset",
        "access_url": "https://www.kaggle.com/datasets/shambhurajejagadale/indian-railway-failure-detectionmaintenance100k",
        "http_status": "Kaggle public API HTTP 403 (auth required)",
        "modalities": "Tabular operational failure/maintenance rows (not high-rate ABA/TRC timeseries)",
        "sampling_or_spacing": "No continuous waveform or corridor chainage",
        "defect_gt_status": "No synchronized onboard waveform + surveyed rail defects",
        "tdms_compatibility": "Incompatible modality & gated authentication",
        "tier": "Tier E",
        "verdict": "REJECT_GATED_TABULAR_NON_WAVEFORM",
        "sha256_verified": "",
    },
    {
        "source_id": "IN_DATAGOVIN_PORTAL",
        "institution": "Government of India Open Government Data (data.gov.in)",
        "title": "OGD India API Search Across railway/track/gauge/metro/axle/rdso/itms",
        "category": "National Open Data Portal",
        "access_url": "https://data.gov.in",
        "http_status": "200 OK (railway=414, track=87, gauge=62, metro=95, axle=0, accelerometer=0, rdso=0, oscillation=0, itms=2 road-traffic)",
        "modalities": "Macroeconomic, electrification, route-km, passenger & project-budget statistical tables only",
        "sampling_or_spacing": "Zero track geometry, oscillation, or accelerometer timeseries",
        "defect_gt_status": "Zero engineering inspection datasets",
        "tdms_compatibility": "Verified negative portal audit",
        "tier": "Tier E",
        "verdict": "REJECT_STATISTICAL_PORTAL_ZERO_VIBRATION",
        "sha256_verified": "",
    },
    {
        "source_id": "IN_METRO_MMRCL_PUNEMETRO",
        "institution": "MMRCL (Mumbai Metro Line 3) & Maha-Metro (Pune Metro)",
        "title": "Public EIA / DPR Documents (Ground-Borne Vibration & Construction PPV Limits)",
        "category": "Environmental / Planning PDFs",
        "access_url": "https://mmrcl.com",
        "http_status": "Public PDFs only (no telemetry repository)",
        "modalities": "16-17 t axle-load assumptions and construction PPV criteria in planning reports",
        "sampling_or_spacing": "Zero onboard ABA or TRC recordings released publicly",
        "defect_gt_status": "None",
        "tdms_compatibility": "No public operational data",
        "tier": "Tier E",
        "verdict": "REJECT_EIA_PLANNING_DOCS_NO_TELEMETRY",
        "sha256_verified": "",
    },
    {
        "source_id": "IN_DATAVERSE_INDIA_HISTORY",
        "institution": "Harvard Dataverse API (4 India queries)",
        "title": "Historical Indian Railway Gauge & Network Maps (doi:10.3886/E198347, E114777)",
        "category": "Economic History Archive",
        "access_url": "https://dataverse.harvard.edu",
        "http_status": "200 OK (4 total hits; 0 engineering/vibration hits)",
        "modalities": "Economic / historical GIS shapefiles only",
        "sampling_or_spacing": "Zero timeseries or sensor data",
        "defect_gt_status": "None",
        "tdms_compatibility": "Verified negative repository search",
        "tier": "Tier E",
        "verdict": "REJECT_HISTORICAL_GIS_ONLY",
        "sha256_verified": "",
    },
]


def update_discovery_register() -> int:
    path = ROOT / "GLOBAL_DATASET_DISCOVERY_REGISTER.csv"
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys())
    existing_keys = {(r["source"], r["record_id"]) for r in rows}
    added = 0
    for s in INDIAN_SOURCES:
        key = ("India_Audit", s["source_id"])
        if key in existing_keys:
            continue
        rows.append({
            "source": "India_Audit",
            "record_id": s["source_id"],
            "title": s["title"],
            "url": s["access_url"],
            "license": s["http_status"],
            "resource_type": s["category"],
            "total_bytes": "",
            "tier": s["tier"],
            "screening_reason": f"{s['verdict']} | {s['defect_gt_status']}",
        })
        added += 1
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def update_admission_matrix() -> int:
    path = ROOT / "DATASET_ADMISSION_MATRIX.csv"
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys())
    existing_ids = {r["corpus_id"] for r in rows}
    curated_india = [
        ("IN_IR_ITMS_TRC_DOCS", "Indian Railways ITMS & TRC Specs (IR Year Book + IRICEN Handbook + RDSO TM/SM/420)", "RDSO / IRICEN / Indian Railways", "India (National Network 1676 mm BG)", "https://nfr.indianrailways.gov.in/railwayboard/uploads/directorate/stat_econ/2024/Year%20Book%202022-23%20English.pdf", "Official Public Document (TM/SM/420 WAF 403)", "Documented onboard ITMS (ABA + LiDAR + geometry) & TRC + GPS-OMS specs (no raw public export)", "Target schema: TM/IM/448 (25 cm spatial) & TM/SM/420 (100 Hz / <=10 Hz LPF carbody CSV)", "0", "Schema documented; zero public track defect coordinates", "Indian chainage / GPS Annexure G-H spec only", "Zero public waveform/GT files downloadable without institutional access", "Tier E", "REJECT_NO_PUBLIC_RAW_EXPORT", "Official systems exist (ITMS, TRC, OMS), but raw datasets and TRC logs are non-public"),
        ("IN_IITM_PONNERI_SHM", "IIT Madras Ponneri Railway Bridge SHM (10.3389/fbuil.2019.00148 + Mendeley hh52mhtndg.2)", "Frontiers / Mendeley Data", "India (Ponneri, Tamil Nadu - 18.3 m Span 1)", "https://data.mendeley.com/datasets/hh52mhtndg/2", "Frontiers CC-BY PDF; Mendeley gated 403 WAF / Author Request", "Wayside fixed bridge structural health monitoring (SHM), NOT onboard vehicle", "16 stationary strain gauges + 8 stationary wayside accelerometers @ 600 Hz (31 train passages)", "1", "Pre/post ~40 loose bridge rivet repair on 1 fixed span; zero rail track defect catalog", "Fixed span piers/midspan only", "Requires corresponding-author request; blocked to automated fetch (HTTP 403)", "Tier E", "REJECT_WAYSIDE_BRIDGE_SHM", "Stationary wayside structural bridge sensors, zero moving-vehicle speed or chainage"),
        ("IN_NWR_DEFECT_IMAGES", "North Western Railway Track Defect Image Corpus (Mendeley 88sh5y3tmj.2)", "Mendeley Data", "India (North Western Railway)", "https://data.mendeley.com/datasets/88sh5y3tmj/2", "CC-BY 4.0", "Static trackside visual defect imagery (YOLOv8)", "7,585 RGB photographs (479.8 MB); zero accelerometers", "0", "Bounding-box image annotations only", "None", "Visual-only", "Tier E", "REJECT_VISION_ONLY", "Zero vibration, speed, or continuous onboard waveforms"),
        ("IN_CSIR_CSIO_OMS", "CSIR-CSIO Portable Oscillation Monitoring System Trials (AR 2006-07)", "CSIR-CSIO Archive", "India (Kalka-Ambala, Ambala-Jalandhar)", "https://www.csio.res.in/upload/annualreport/CSIO%20AR%202006-07.pdf", "Official Public Report", "Historical carbody oscillation trial report", "89C52 portable triaxial <=1g carbody accel + track distance", "0", "Narrative summary only; zero raw recordings", "Mentioned Kalka-Ambala & Ambala-Jalandhar routes", "No downloadable raw/summary data files", "Tier E", "REJECT_REPORT_ONLY_NO_RAW_FILES", "Raw field trial files are not archived online"),
        ("IN_ACADEMIC_CLOSED_SIM", "Indian Academic Track/Coach Papers (IIT Kanpur Kumawat 2021, IIT Roorkee 2026, RDSO 2019, NIT Jalandhar 2023)", "Springer / IEEE / Elsevier / IOP", "India (IITs, NITJ, RDSO)", "https://doi.org/10.1007/978-3-030-77234-5_20", "Mixed OA / Closed Paywall", "Analytical Euler-Bernoulli / multibody simulations and paywalled papers", "Simulation equations (Kumawat IEV Stuttgart field work cited as future work)", "0", "Zero companion Indian raw waveform + defect archives in Zenodo/Figshare/Mendeley", "None", "Zero downloadable datasets across OpenAlex IN top 50 hits", "Tier E", "REJECT_CLOSED_OR_SIMULATION_ONLY", "No public raw Indian vibration corpus exists across audited papers"),
    ]
    for tup in curated_india:
        if tup[0] in existing_ids:
            continue
        rows.append(dict(zip(fieldnames, tup)))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def update_manifest_and_summary(n_indian: int, n_global: int, n_admit: int) -> None:
    artifacts = [
        {"filename": "docs/IR_Year_Book_2022_23_English.pdf", "bytes": 2652056, "sha256": "9d20bf25ddb1e38f4c4826a01d536821e5e5b28cad680924d44d3d49e264e3df", "note": "Official IR Year Book 2022-23 (pp.117-118 ITMS/TRC docs)"},
        {"filename": "docs/IRICEN_Handbook_Track_Maintenance_v1.pdf", "bytes": 14434530, "sha256": "1aa224cea09b1f3897721c5e01e1d1df8a88ec424ba687896fdeab61890641b9", "note": "IRICEN Track Maintenance Handbook (608 pp., TRC ch.6)"},
        {"filename": "docs/CSIR_CSIO_Annual_Report_2006_07.pdf", "bytes": 95425943, "sha256": "19db89fa8d08527214830cbf1be348771d1805f646577282d674066ccc5c2cf5", "note": "CSIR-CSIO AR 2006-07 (portable OMS trials)"},
        {"filename": "frontiers_ponneri.pdf", "bytes": 10735578, "sha256": "9a6dd5a23fda21579356e58e76213affd3e3479e28f1839862c02336512e0393", "note": "IIT Madras Ponneri bridge SHM open-access paper (14 pp., 600 Hz wayside)"},
        {"filename": "tum_kumawat_iitk_2021.pdf", "bytes": 574675, "sha256": "ee4d4a65274012d64fdea3241e27ee8c2a9cafa8da4c52ddc3c40d190a6e7f6c", "note": "Kumawat IIT Kanpur + Univ Stuttgart 2021 analytical paper (12 pp.)"},
        {"filename": "zenodo_20080275_Indigenous_ITMS.pdf", "bytes": 364113, "sha256": "c439375b91c4675049b7c0fc6fff0d41d7e0308ac1f4ec60f73af47a5ea47b4d", "note": "Student ESP32 narrow-gauge ITMS project PDF (8 pp.)"},
        {"filename": "gh_tanish_sample_track.csv", "bytes": 204, "sha256": "fbaa07536c0fb544d2e21605b231a8c56df4b2917b360fc1b5e35011956d99ff", "note": "GitHub Tanish2win/ITMS-IRIS 3-row illustrative demo CSV"},
        {"filename": "gh_sneha_cropped_points.csv", "bytes": 54463, "sha256": "216cd1b0f25abad04ebdcf2a01e2630de167ec5fd0e12e8af33dfd4523aadda9", "note": "GitHub Snehanaik-754 2D rail-head laser scan sample (4,636 lines)"},
    ]
    summary = {
        "campaign": "Indian Railway Vibration and Track Geometry Discovery Audit",
        "qualifying_onboard_indian_datasets_found": 0,
        "tier_a_count": 0,
        "tier_b_count": 0,
        "tier_c_count": 0,
        "indian_sources_register_rows": n_indian,
        "updated_global_register_rows": n_global,
        "updated_admission_matrix_rows": n_admit,
        "programmatic_api_totals": {
            "custom_india_api_raw_hits": 341,
            "source_breakdown": {"Zenodo": 282, "Figshare": 2, "GitHub": 7, "OpenAlex_IN": 50},
            "mendeley_india_queries_hits": 0,
            "harvard_dataverse_india_hits": 4,
            "data_gov_in_title_counts": {
                "railway": 414,
                "track": 87,
                "gauge": 62,
                "metro": 95,
                "itms_non_rail": 2,
                "axle": 0,
                "accelerometer": 0,
                "derail": 0,
                "oscillation": 0,
                "vibration": 0,
                "rdso": 0,
            },
        },
        "verified_blocking_statuses": {
            "rdso_tm_sm_420_pdf": "HTTP 403 WAF on CLI curl (specs cross-verified via web index)",
            "ponneri_mendeley_file": "HTTP 403 WAF on CLI curl (author request gated; wayside 600 Hz bridge SHM)",
            "kaggle_indian_railway_failure_100k": "HTTP 403 API (auth required; tabular maintenance ops, non-waveform)",
            "nit_jalandhar_sciencedirect_pdf": "HTTP 403 WAF",
            "iop_chellaswamy_2018_pdf": "Paywall HTML landing (200 OK)",
            "iricen_publications_endpoints": "HTTP 404 on /Publications, /Download, /books.html",
        },
        "verified_downloaded_indian_artifacts": artifacts,
    }
    (EVIDENCE / "indian_discovery_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    man_path = ROOT / "DATA_ACQUISITION_MANIFEST.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["deduplicated_register_rows"] = n_global
    man["curated_deep_audited_corpora"] = n_admit
    man["indian_campaign_summary"] = {
        "qualifying_onboard_indian_datasets_found": 0,
        "indian_sources_audited": n_indian,
        "scientific_conclusion": "Operational Indian systems (RDSO ITMS TM/IM/448, TRC, GPS-OMS TM/SM/420) are documented, but zero public raw vibration + defect datasets exist online. Continue TDMS R&D on Rail-VIVID + OnboardEU without claiming Indian validation.",
        "verified_indian_reference_artifacts": artifacts,
    }
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")


def main() -> None:
    reg_path = ROOT / "INDIAN_RAILWAY_SOURCES_REGISTER.csv"
    fieldnames = list(INDIAN_SOURCES[0].keys())
    with reg_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(INDIAN_SOURCES)

    n_global = update_discovery_register()
    n_admit = update_admission_matrix()
    update_manifest_and_summary(len(INDIAN_SOURCES), n_global, n_admit)
    print(f"Wrote {len(INDIAN_SOURCES)} Indian register rows | global={n_global} | admission={n_admit}")


if __name__ == "__main__":
    main()
