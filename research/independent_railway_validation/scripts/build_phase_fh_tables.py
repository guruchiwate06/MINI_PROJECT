#!/usr/bin/env python3
"""Generate PHYSICAL_SITE_PROVENANCE_REGISTER.csv and SENSOR_COMPATIBILITY_MATRIX.csv."""
from __future__ import annotations
import csv
import json
from pathlib import Path

OUT_ROOT = Path(r"E:\Mini-Project\code\worktrees\MINI_PROJECT_indep_val\research\independent_railway_validation")
OV = Path(r"E:\Mini-Project\data\external_discovery\onboardeu_16980643\dataset_overview.csv")

def build_site_register() -> None:
    rows = []
    with OV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            loc = r["location_identifier"]
            desc = r["location_description"]
            dlow = desc.lower()
            if "corrugat" in dlow:
                cls = "corrugation"
            elif "squat" in dlow:
                cls = "squat"
            elif "joint" in dlow:
                cls = "rail_joint"
            elif "broken" in dlow:
                cls = "broken_rail"
            elif "frog" in dlow:
                cls = "worn_frog"
            elif "transition" in dlow:
                cls = "slab_ballast_transition"
            else:
                cls = "other"
            # Determine nominal defect span half-width from metadata description only
            if loc == "Y27_1545050":
                span = "[-4.5, +4.5] m (9 m described)"
            elif loc == "Y457_545050":
                span = "[-7.0, +7.0] m (14 m described)"
            elif loc == "Y617_3285050":
                span = "[-15.0, +15.0] m (30 m narrow curve described)"
            elif loc == "Y27_18650100":
                span = "[-43.0, +43.0] m (86 m on 150 m excerpt)"
            elif loc == "Y40_285050":
                span = "2 spots, 12 m apart"
            elif loc == "X1666_175050":
                span = "2 spots, 13.3 m apart"
            elif loc == "X1198_2985050":
                span = "2 spots, 1.6 m apart"
            elif loc == "X590_33050":
                span = "4 spots (+4.5, +9.3, +12 m)"
            else:
                span = "Point / local cluster near d=0 m"
            rows.append({
                "site_id": f"OBEU_{loc}",
                "corpus": "OnboardEU_16980643",
                "corridor_prefix": loc.split("_")[0],
                "defect_class": cls,
                "n_vehicles": r["number_of_vehicles"],
                "n_journeys": r["number_of_journeys_total"],
                "date_first": r["local_time_start_first_journey"][:10],
                "date_last": r["local_time_start_last_journey"][:10],
                "spatial_span_metadata": span,
                "gt_evidence_basis": "Visual track inspection tag + vehicle odometer distance (CC-BY-4.0)",
                "evaluation_tier": "Tier B (Held-out site excerpt / stitched corridor)",
                "description": desc,
            })

    # CITEF 2 verified symptom-selected corrugation intervals
    for iv, span_m in [("Interval_A", "4855-4914 m"), ("Interval_B", "5239-5326 m")]:
        rows.append({
            "site_id": f"CITEF_{iv}",
            "corpus": "CITEF_16569018",
            "corridor_prefix": "Madrid_Corridor",
            "defect_class": "corrugation",
            "n_vehicles": "1",
            "n_journeys": "4",
            "date_first": "2024",
            "date_last": "2024",
            "spatial_span_metadata": span_m,
            "gt_evidence_basis": "Photographed severe ~28.5 mm corrugation (flanks unverified)",
            "evaluation_tier": "Tier C (Spectral corroboration only)",
            "description": f"Severe rail corrugation {iv} (~28.5 mm wavelength)",
        })

    out_p = OUT_ROOT / "PHYSICAL_SITE_PROVENANCE_REGISTER.csv"
    with out_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} external site provenance rows to {out_p.name}")

def build_sensor_csv() -> None:
    rows = [
        {
            "corpus": "Rail-VIVID (Reference)",
            "channels": "Ch1_FrontBogie_Z, Ch2_FrontAxle_Z(engine_noise), Ch3_BackBogie_Z, Ch4_BackAxle_Z, Ch5_FrontBody_Z, Ch6_MidBody_Z",
            "units": "g (9.80665 m/s^2, DC-removed)",
            "fs_hz": 2000.0,
            "antialias_or_lpf_hz": 500.0,
            "baseline_iqr_g": "Ch1:0.212, Ch3:0.229, Ch4:0.792",
            "window_samples_target": "1000 (0.50 s, hop 500 = 0.25 s)",
            "spatial_sync_source": "1 Hz GNSS linearly interpolated to window midpoints",
            "direct_rf18_compatible": "Reference source",
            "recommended_transfer_bridge": "Train frozen PCMC-2 perm5 (6-ch) & RF_Axle_Ch4 (single clean unsprung Z channel) on dev folds only",
        },
        {
            "corpus": "OnboardEU (16980643)",
            "channels": "left_acc_vz, right_acc_vz, left_acc_vx, right_acc_vx, left_acc_vy, right_acc_vy (6-axis left/right axle-box)",
            "units": "m/s^2 (raw DC ~9.81 m/s^2 retained on vz; divide by 9.80665 + DC-subtract)",
            "fs_hz": 4000.0,
            "antialias_or_lpf_hz": "None native on 4kHz; apply 2:1 polyphase resample_poly + 500 Hz Butterworth LPF",
            "baseline_iqr_g": "Y617 off-defect @4.65 m/s: 0.10-0.12 g",
            "window_samples_target": "2000 raw -> 1000 @2kHz (0.50 s); resample to 0.50m grid inside [-50,+50]m",
            "spatial_sync_source": "4000 Hz wheel-odometer/georef relative distance (m)",
            "direct_rf18_compatible": "NO without transform: 9.80665x scale error + 6-station carbody/bogie mismatch",
            "recommended_transfer_bridge": "1) Vertical axle-box match (Ch4 RF_Axle on L/R vz in g); 2) Per-run standardized PCMC-PhysNorm (IQR/MAD/HF250-450/Entropy); 3) Mapped 6-ch PCMC-2 stress test",
        },
        {
            "corpus": "CITEF (16569018)",
            "channels": "Vi_y (2x vertical axle-box), So_y (48 kHz audio)",
            "units": "m/s^2 (nominal mean ~1.1-1.3, std ~5.9-9.1)",
            "fs_hz": 4000.0,
            "antialias_or_lpf_hz": "24-34 mm spatial bandpass at dx=0.004 m",
            "baseline_iqr_g": "40 km/h run median IQR ~0.42 g",
            "window_samples_target": "1.0 m spatial windows (dx=0.004 m -> 250 samp)",
            "spatial_sync_source": "Vi_pks chainage (km) @ 4000 Hz",
            "direct_rf18_compatible": "NO (only 2 vertical channels)",
            "recommended_transfer_bridge": "Tier C spatial wavelength FFT (24-34 mm) & vertical axle-box check",
        },
        {
            "corpus": "DR-Train (5816232)",
            "channels": "LRV4306: 5ch truck/cab; LRV4313: 8ch body/axle",
            "units": "Uncalibrated raw units (MCOS header opaque without licensed MATLAB)",
            "fs_hz": 1600.0,
            "antialias_or_lpf_hz": "Unverified",
            "baseline_iqr_g": "Unverified",
            "window_samples_target": "Full traversal summary features (phase3)",
            "spatial_sync_source": "1 Hz relative GPS (no Region 4 layout CSV)",
            "direct_rf18_compatible": "NO",
            "recommended_transfer_bridge": "Tier C unsupervised cross-day distributional rank stability only",
        },
        {
            "corpus": "OnboardEU Georef (16368240)",
            "channels": "Carbody IMU (acc_x/y/z, gyr_x/y/z)",
            "units": "m/s^2 & rad/s",
            "fs_hz": 98.5,
            "antialias_or_lpf_hz": "<49 Hz Nyquist (too low for rail impacts)",
            "baseline_iqr_g": "N/A",
            "window_samples_target": "N/A",
            "spatial_sync_source": "UKF map-matched to 89-edge Braunschweig GPKG",
            "direct_rf18_compatible": "NO (Tier D topology context only)",
            "recommended_transfer_bridge": "N/A (zero defect GT)",
        },
    ]
    out_p = OUT_ROOT / "SENSOR_COMPATIBILITY_MATRIX.csv"
    with out_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_p.name}")

if __name__ == "__main__":
    build_site_register()
    build_sensor_csv()
