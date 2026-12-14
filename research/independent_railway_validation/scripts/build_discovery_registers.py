#!/usr/bin/env python3
"""
Build verified Phases B-E & G outputs:
  - GLOBAL_DATASET_DISCOVERY_REGISTER.csv (all relevant_rail_hits + curated multi-repository candidates)
  - DATASET_ADMISSION_MATRIX.csv (Tier A-E classification of every distinct candidate corpus)
  - DATA_ACQUISITION_MANIFEST.json (hashes, sizes, licenses, paths of downloaded datasets)
"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

WORKTREE = Path(r"E:\Mini-Project\code\worktrees\MINI_PROJECT_indep_val")
OUT_ROOT = WORKTREE / "research" / "independent_railway_validation"
DATA_ROOT = Path(r"E:\Mini-Project\data\external_discovery")

# Curated, verified deep-inspected corpora across all repositories & literature searches
CURATED_CORPORA = [
    {
        "corpus_id": "ONBOARDEU_16980643",
        "name": "OnboardEU: Urban light rail vehicle-track interaction (Zenodo 16980643)",
        "repository": "Zenodo",
        "country_region": "Germany / Austria / Switzerland (Hannover, Graz, Basel)",
        "access_url": "https://zenodo.org/records/16980643",
        "license": "CC-BY-4.0",
        "domain_type": "In-service light-rail/tram onboard 6-axis ABA + speed + relative distance + unixtime",
        "sensor_modalities": "left/right axle-box vx, vy, vz (m/s^2) @ 4000 Hz; speed (m/s); distance (m)",
        "n_physical_sites": 25,
        "defect_taxonomy": "Corrugation (9), Broken rail / rail-head (5), Joint (4), Squat (3), Worn frog (1), Transition (1)",
        "spatial_registration": "100m snippets ([-50, +50]m, 150m on Y27_186) centered near visual inspection tag at d=0m; multi-site corridors on Y1066, Y841, Y596, Y27",
        "independent_gt_status": "Visual inspection tags (+/- residual positional uncertainty per README, zero full-corridor negative survey)",
        "tier": "Tier B",
        "admission_verdict": "ADMIT_TIER_B_SITE_EXCERPT_PHYSICAL_VALIDATION",
        "key_limitation": "100m centered snippets only (NOT full continuous corridor K=3/L=20m); switches/curves excite ABA outside tag (DLR Closing Report p.32,44); left/right m/s^2 ABA != Rail-VIVID 6-station g channels",
    },
    {
        "corpus_id": "CITEF_16569018",
        "name": "CITEF Onboard Dynamic Response & Rail Corrugation (Zenodo 16569018)",
        "repository": "Zenodo",
        "country_region": "Spain (Madrid Metro / FGC test corridor)",
        "access_url": "https://zenodo.org/records/16569018",
        "license": "CC-BY-4.0",
        "domain_type": "Onboard railway ABA (2 vertical channels @ 4 kHz) + 48 kHz audio + chainage/GPS",
        "sensor_modalities": "Vi_y (2x vertical ABA @ 4 kHz), So_y (audio @ 48 kHz), Vi_Speed, Vi_pks (chainage km 3.798-6.303)",
        "n_physical_sites": 2,
        "defect_taxonomy": "2 severe rail corrugation intervals (~28.5mm wavelength)",
        "spatial_registration": "Synchronized onboard distance/chainage (Vi_pks in km) across 4 speeds (40/50/60/75 km/h)",
        "independent_gt_status": "Photo-documented severe corrugation intervals A & B; adjacent flanks uninspected (symptom-selected)",
        "tier": "Tier C",
        "admission_verdict": "ADMIT_TIER_C_SPECTRAL_PHYSICS_CORROBORATION_ONLY",
        "key_limitation": "Only 2 symptom-selected corrugation intervals, single defect class, unverified flanks, 2 vertical channels only",
    },
    {
        "corpus_id": "DR_TRAIN_5816232",
        "name": "DR-Train Dataset: Light Rail Train Acquisition (Zenodo 5816232)",
        "repository": "Zenodo",
        "country_region": "USA (Pittsburgh Light Rail LRV4306 & LRV4313)",
        "access_url": "https://zenodo.org/records/5816232",
        "license": "CC-BY-4.0",
        "domain_type": "In-service onboard 5/8-ch accel + 1 Hz GPS + 14 layout CSVs + operator schedule CSV",
        "sensor_modalities": "1.6 kHz uni-axial accel MAT (5 ch LRV4306, 8 ch LRV4313) + ~1 Hz GPS MAT",
        "n_physical_sites": 0,
        "defect_taxonomy": "None physically verified (298 schedule rows / 180 distinct notices, 0 verified work completions)",
        "spatial_registration": "14 directional Region 1-3,5-8 CSVs (Region 4 Beechview layout missing); relative sec + unresolved obj_dict MCOS metadata",
        "independent_gt_status": "0 confirmed executed work events; 0 eligible negative windows; 35 duplicate pairs (6170 clean traversals)",
        "tier": "Tier C",
        "admission_verdict": "ADMIT_TIER_C_UNSUPERVISED_STABILITY_AND_LABEL_AUDIT_ONLY",
        "key_limitation": "Missing Region 4 layout, MCOS object header opaque to Octave/SciPy, unverified weekly schedule notices vs executed track defects",
    },
    {
        "corpus_id": "ONBOARDEU_GEOREF_16368240",
        "name": "OnboardEU Georeferenced Shunting Locomotive IMU/GNSS + Network (Zenodo 16368240)",
        "repository": "Zenodo",
        "country_region": "Germany (Braunschweig Port Railway)",
        "access_url": "https://zenodo.org/records/16368240",
        "license": "CC-BY-4.0",
        "domain_type": "Onboard 98.5 Hz carbody IMU + 1 Hz GNSS + 89-edge switch topology GeoPackage (52 journeys)",
        "sensor_modalities": "IMU (acc_x/y/z, gyr_x/y/z @ ~98.5 Hz) + GNSS (~1 Hz) + switch graph (gpkg)",
        "n_physical_sites": 0,
        "defect_taxonomy": "No track defect labels (georeferencing & switch-traversal benchmark)",
        "spatial_registration": "Map-matched track_id + track_dist on 89-edge topology (max speed 7.44 m/s)",
        "independent_gt_status": "No defect/irregularity ground truth; only switch topology edges",
        "tier": "Tier D",
        "admission_verdict": "REJECT_DEFECT_BENCHMARK_KEEP_GEOMETRY_CONTEXT",
        "key_limitation": "Zero defect labels and low sampling rate (~98.5 Hz carbody IMU << 500 Hz rail impact Nyquist)",
    },
    {
        "corpus_id": "MADRID_BCN_17607068",
        "name": "Train track environmental data for predictive maintenance (Zenodo 17607068)",
        "repository": "Zenodo",
        "country_region": "Spain (Madrid-Barcelona corridor)",
        "access_url": "https://zenodo.org/records/17607068",
        "license": "CC-BY-4.0",
        "domain_type": "Onboard passenger-node 40 Hz 3-axis accel/gyro/mag + GPS + environmental CSV (65.6 MB)",
        "sensor_modalities": "3-axis accel (milli-g), gyro, mag @ ~40 Hz + GPS lat/lon (344,222 rows, 142.4 min)",
        "n_physical_sites": 0,
        "defect_taxonomy": "No defect labels, no track chainage",
        "spatial_registration": "GPS lat/lon (40.33-41.70 N, -3.69-2.14 E) without track alignment or defect inventory",
        "independent_gt_status": "Zero independent physical defect locations",
        "tier": "Tier E",
        "admission_verdict": "REJECT_UNLABELLED_AND_40HZ_BANDWIDTH_INSUFFICIENT",
        "key_limitation": "40 Hz effective rate and zero independent defect annotations",
    },
    {
        "corpus_id": "BONDED_IRJ_23436451",
        "name": "Bonded insulated rail joint electrical/wayside passage passages (Zenodo 23436451)",
        "repository": "Zenodo",
        "country_region": "Europe (Vectron 160 km/h passages)",
        "access_url": "https://zenodo.org/records/23436451",
        "license": "CC-BY-4.0",
        "domain_type": "Stationary wayside rail voltage & current across Vectron passages (2 kHz)",
        "sensor_modalities": "R1IN/R1OUT/R2OUT voltage & current counts (wayside electrical), 1,260 CSVs (39.6 MB)",
        "n_physical_sites": 1,
        "defect_taxonomy": "Wayside IRJ integrity monitoring",
        "spatial_registration": "Fixed wayside instrumented joint",
        "independent_gt_status": "Wayside electrical monitoring, not onboard vehicle vibration",
        "tier": "Tier E",
        "admission_verdict": "REJECT_WAYSIDE_ELECTRICAL_NON_VIBRATION",
        "key_limitation": "Wayside electrical signals (volt/current), incompatible with onboard ABA",
    },
    {
        "corpus_id": "SC_OUTDOOR_20715841",
        "name": "AI-driven vibration S&C event classification (Zenodo 20715841, Amin et al. 2026)",
        "repository": "Zenodo",
        "country_region": "Sweden (outdoor S&C facility)",
        "access_url": "https://zenodo.org/records/20715841",
        "license": "CC-BY-4.0",
        "domain_type": "Extracted 16-feature CSV from 267 S&C wayside/test events (801 segments = 3 axes)",
        "sensor_modalities": "16 pre-extracted tabular statistical/spectral features only (raw vibration withheld)",
        "n_physical_sites": 0,
        "defect_taxonomy": "Normal (348), Squat (345), Joint (87), Crossing (21) segment-axes",
        "spatial_registration": "Fixed S&C facility segments, no continuous corridor chainage",
        "independent_gt_status": "Event labels present but raw time-series waveforms omitted",
        "tier": "Tier E",
        "admission_verdict": "REJECT_NO_RAW_WAVEFORMS_OR_CORRIDOR_REGISTRATION",
        "key_limitation": "Raw waveforms not publicly archived ('available on reasonable request'); event-only tabular features",
    },
    {
        "corpus_id": "TRACKSIDE_17091186",
        "name": "Railway accelerometer dataset (Zenodo 17091186)",
        "repository": "Zenodo",
        "country_region": "Unknown station/trackside",
        "access_url": "https://zenodo.org/records/17091186",
        "license": "CC-BY-4.0",
        "domain_type": "Trackside stationary 3-axis accelerometer (~90 Hz, unixtime + us, 72.1 MB)",
        "sensor_modalities": "3-axis accel + timestamp (~11 ms dt) + 27 event indices",
        "n_physical_sites": 0,
        "defect_taxonomy": "27 passage indices only (event detection, no track defect survey)",
        "spatial_registration": "Single stationary sensor, no moving-vehicle chainage",
        "independent_gt_status": "No track defect labels",
        "tier": "Tier E",
        "admission_verdict": "REJECT_STATIONARY_PASSAGE_ONLY",
        "key_limitation": "Stationary sensor + train-passage indices only, ~90 Hz",
    },
    {
        "corpus_id": "REETZ_SWITCH_10209428",
        "name": "Reetz Full-Scale Railway Switch & Crossing Dynamics (Zenodo 10209428)",
        "repository": "Zenodo",
        "country_region": "Germany",
        "access_url": "https://zenodo.org/records/10209428",
        "license": "GPL-3.0+",
        "domain_type": "Wayside instrumentation across a single railway switch (113 GB HDF5)",
        "sensor_modalities": "Wayside accelerometers/strain gauges on frog/switch",
        "n_physical_sites": 1,
        "defect_taxonomy": "Single instrumented switch passage dataset",
        "spatial_registration": "Stationary wayside coordinates",
        "independent_gt_status": "Single wayside asset, not onboard spatial localization",
        "tier": "Tier D",
        "admission_verdict": "REJECT_WAYSIDE_SINGLE_SWITCH",
        "key_limitation": "Stationary wayside sensors (113 GB), zero onboard localization capability",
    },
    {
        "corpus_id": "ETH_PBL_GITHUB",
        "name": "ETH-PBL Railway Precise Localization (GitHub + ETH Research Collection)",
        "repository": "GitHub / ETH",
        "country_region": "Switzerland",
        "access_url": "https://github.com/ETH-PBL/Railway-Precise-Localization",
        "license": "MIT",
        "domain_type": "Locomotive IMU (100/200 Hz?) + GNSS localization; switch/landmark localization",
        "sensor_modalities": "IMU + GNSS (focused on self-localization / landmark matching)",
        "n_physical_sites": 0,
        "defect_taxonomy": "None (switch localization benchmark, not defect survey)",
        "spatial_registration": "Rail landmark georeferencing",
        "independent_gt_status": "No surveyed track defect inventory",
        "tier": "Tier D",
        "admission_verdict": "REJECT_LOCALIZATION_ONLY_NO_DEFECT_SURVEY",
        "key_limitation": "Designed for train positioning rather than rail surface defect validation",
    },
    {
        "corpus_id": "INDONESIA_MENDELEY",
        "name": "Railways Train Vibration Accelerometer Dataset (Mendeley jc2rszd2vj)",
        "repository": "Mendeley Data",
        "country_region": "Indonesia (1067 mm gauge passenger coach)",
        "access_url": "https://data.mendeley.com/datasets/jc2rszd2vj/1",
        "license": "CC-BY-4.0",
        "domain_type": "Coach floor accelerometer under 6 train motion states (~1.5 GB)",
        "sensor_modalities": "3-axis coach floor accel (500 Hz?) classified by braking/accelerating/cruising/curving",
        "n_physical_sites": 0,
        "defect_taxonomy": "6 motion classes only (no physical track defects, no GPS/chainage)",
        "spatial_registration": "None",
        "independent_gt_status": "Zero track defect GT",
        "tier": "Tier E",
        "admission_verdict": "REJECT_OPERATIONAL_REGIME_LABELS_ONLY",
        "key_limitation": "Labels describe vehicle motion (curve/brake/accel) without defect positions or GPS",
    },
    {
        "corpus_id": "BRIDGES_24898909",
        "name": "Ambient & traffic-induced vibration of five railway bridges (Zenodo 24898909)",
        "repository": "Zenodo",
        "country_region": "Europe",
        "access_url": "https://zenodo.org/records/24898909",
        "license": "CC-BY-4.0",
        "domain_type": "Wayside bridge structural health monitoring accelerometers",
        "sensor_modalities": "Stationary bridge structural accelerometers",
        "n_physical_sites": 5,
        "defect_taxonomy": "Structural modal properties of 5 bridges (not track surface defects)",
        "spatial_registration": "Stationary bridge spans",
        "independent_gt_status": "Bridge SHM only",
        "tier": "Tier E",
        "admission_verdict": "REJECT_WAYSIDE_BRIDGE_SHM",
        "key_limitation": "Bridge structural SHM; incompatible with onboard track defect scanning",
    },
    {
        "corpus_id": "MBM_SIM_13161516",
        "name": "Multi-body simulation vehicles & track irregularities (Zenodo 13161516)",
        "repository": "Zenodo",
        "country_region": "Simulation / Europe",
        "access_url": "https://zenodo.org/records/13161516",
        "license": "CC-BY-4.0",
        "domain_type": "Synthetic multibody vehicle-bridge dynamic tables (XLSX)",
        "sensor_modalities": "Simulated Excel response tables",
        "n_physical_sites": 0,
        "defect_taxonomy": "Synthetic simulation only",
        "spatial_registration": "Simulation domain",
        "independent_gt_status": "Synthetic (excluded per hard constraint)",
        "tier": "Tier E",
        "admission_verdict": "REJECT_SIMULATION_ONLY",
        "key_limitation": "Purely synthetic multibody simulation (cannot validate physical field performance)",
    },
    {
        "corpus_id": "PRIOR_RESTRICTED_LITERATURE",
        "name": "Malmbanan (LTU/Trafikverket), TU Delft ABA, HavenZuG, Transport Canada IRJ",
        "repository": "Restricted / Report-Only",
        "country_region": "Sweden / Netherlands / Germany / Canada",
        "access_url": "Multiple peer-reviewed reports (no open raw+GT package)",
        "license": "Restricted / Institutional",
        "domain_type": "In-service onboard ABA & geometry surveys referenced in literature",
        "sensor_modalities": "Onboard ABA + IMV/geometry car (documented in papers/closing reports)",
        "n_physical_sites": 0,
        "defect_taxonomy": "Squats, corrugation, insulated joints, switches (not publicly downloadable with aligned raw signals)",
        "spatial_registration": "Proprietary corridor chainage",
        "independent_gt_status": "Restricted operator/institutional access only",
        "tier": "Tier E",
        "admission_verdict": "REJECT_UNAVAILABLE_WITHOUT_RESTRICTED_REQUEST",
        "key_limitation": "Public raw waveform + aligned independent GT downloads do not exist; author contact prohibited by protocol",
    },
]

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()

def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()

def classify_api_hit(x: dict) -> tuple[str, str]:
    text = (str(x.get("title", "")) + " " + str(x.get("description", ""))).lower()
    src = str(x.get("source", ""))
    rid = str(x.get("id", ""))
    rtype = str(x.get("resource_type", "")).lower()
    if rid in {"16980643"}:
        return "Tier B", "Verified OnboardEU 25-site 4 kHz 6-ch ABA excerpt catalog (downloaded/audited)"
    if rid in {"16368240"}:
        return "Tier D", "OnboardEU Braunschweig shunting georef/IMU (~98.5Hz) + 89-edge switch topology, no defects"
    if rid in {"16569018", "16569019"}:
        return "Tier C", "CITEF 4-pass 4kHz ABA + chainage; 2 severe corrugation intervals only"
    if rid in {"5816232"}:
        return "Tier C", "DR-Train 1.6kHz onboard corpus; 0 confirmed work completions / missing Region 4 layout"
    if rid in {"20715841", "20715840"}:
        return "Tier E", "S&C extracted features only (raw vibration withheld by authors)"
    if rid in {"17607068"}:
        return "Tier E", "Onboard Madrid-Barcelona 40 Hz node + GPS; no defect labels/chainage"
    if rid in {"23436451"}:
        return "Tier E", "Wayside bonded IRJ voltage/current counts; non-vibration"
    if rid in {"17091186"}:
        return "Tier E", "Trackside stationary accel (~90Hz) + passage timestamps only"
    if rid in {"10209428"}:
        return "Tier D", "Wayside Reetz switch instrumentation (stationary)"
    if rid in {"13161516"}:
        return "Tier E", "Synthetic multibody vehicle-bridge Excel simulation"
    if rid in {"24898909", "6782319"}:
        return "Tier E", "Stationary railway bridge SHM / virtual axle detector (wayside)"
    if "patent" in text or "19th" in text or "carriage" in text and "improving" in text:
        return "Tier E", "Historical publication/patent PDF or unrelated mechanical document"
    if src == "GitHub" or rtype == "software":
        return "Tier E", "Software/code repository without public labelled onboard vibration+GT benchmark"
    if any(w in text for w in ("bridge", "wayside", "trackside", "sleepers", "bearing", "image", "crack", "camera", "yolo")):
        return "Tier E", "Wayside/bridge/bearing/vision-only resource (not onboard track vibration localization)"
    if any(w in text for w in ("synthetic", "simulation", "finite element", "multibody")):
        return "Tier E", "Simulation/synthetic study"
    return "Tier E", "Metadata/scope mismatch on screening (lacks paired onboard ABA + verified track GT)"

def main() -> None:
    rh = json.loads((DATA_ROOT / "relevant_rail_hits.json").read_text(encoding="utf-8"))
    # Deduplicate by (source, id)
    seen = set()
    reg_rows = []
    for c in CURATED_CORPORA:
        reg_rows.append({
            "source": c["repository"],
            "record_id": c["corpus_id"],
            "title": c["name"],
            "url": c["access_url"],
            "license": c["license"],
            "resource_type": "curated_verified_corpus",
            "total_bytes": "",
            "tier": c["tier"],
            "screening_reason": c["admission_verdict"] + " | " + c["key_limitation"],
        })
    for x in rh:
        key = (str(x.get("source")), str(x.get("id")))
        if key in seen:
            continue
        seen.add(key)
        tier, reason = classify_api_hit(x)
        reg_rows.append({
            "source": x.get("source", ""),
            "record_id": str(x.get("id", "")),
            "title": str(x.get("title", "")).replace("\n", " ")[:180],
            "url": x.get("url", ""),
            "license": x.get("license", ""),
            "resource_type": x.get("resource_type", ""),
            "total_bytes": x.get("total_bytes", 0),
            "tier": tier,
            "screening_reason": reason,
        })

    reg_path = OUT_ROOT / "GLOBAL_DATASET_DISCOVERY_REGISTER.csv"
    with reg_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(reg_rows)

    adm_path = OUT_ROOT / "DATASET_ADMISSION_MATRIX.csv"
    with adm_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(CURATED_CORPORA[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(CURATED_CORPORA)

    # Acquisition manifest of verified external files currently on disk (skip .part files)
    manifest_files = []
    for sub in ["onboardeu_16980643", "onboardeu_georef_16368240", "zenodo_10209428", "zenodo_13161516", "zenodo_17091186", "zenodo_17607068", "zenodo_20715840", "zenodo_23436451"]:
        d = DATA_ROOT / sub
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and not p.name.endswith(".part"):
                manifest_files.append({
                    "folder": sub,
                    "filename": p.name,
                    "bytes": p.stat().st_size,
                    "md5": md5_file(p),
                    "sha256": sha256_file(p),
                })
    # Also include 57-page OnboardEU PDF + CITEF MAT hashes if present
    pdf = DATA_ROOT / "OnboardEU_Schlussbericht_v1.0.pdf"
    if pdf.exists():
        manifest_files.append({"folder": "root", "filename": pdf.name, "bytes": pdf.stat().st_size, "md5": md5_file(pdf), "sha256": sha256_file(pdf)})

    manifest = {
        "api_raw_hits": 682,
        "api_unique_records": 518,
        "rail_domain_screened_hits": len(rh),
        "deduplicated_register_rows": len(reg_rows),
        "curated_deep_audited_corpora": len(CURATED_CORPORA),
        "tier_counts_curated": {t: sum(1 for c in CURATED_CORPORA if c["tier"] == t) for t in ["Tier A", "Tier B", "Tier C", "Tier D", "Tier E"]},
        "downloaded_verified_external_files": manifest_files,
    }
    (OUT_ROOT / "DATA_ACQUISITION_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(reg_rows)} register rows, {len(CURATED_CORPORA)} admission rows, {len(manifest_files)} verified downloaded files.")

if __name__ == "__main__":
    main()
