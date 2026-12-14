# Frozen External Validation Protocol (Phase J)

**Protocol Status:** **FROZEN BEFORE EXECUTING HELD-OUT EXTERNAL EVALUATION**  
**Lock Date:** `2026-12-14`  
**Target Branch:** `research/independent-railway-validation`  
**Runner Script:** `research/independent_railway_validation/scripts/run_external_validation.py`

## 1. Scientific Role & Tier Boundary

No public dataset identified in Phases B–E qualifies for **Tier A** full-route `K=3` validation against a complete negative survey. **OnboardEU (`Zenodo 16980643`)** is therefore validated strictly as a **Tier B Multi-Site External Physical Generalization & Localization Benchmark**, cleanly segregated from Rail-VIVID's Tier A internal corridor endpoints, and **CITEF (`Zenodo 16569018`)** serves as a **Tier C Wavelength-Band Spectral Physics Corroboration**.

## 2. Exact Pre-Registered Held-Out Cohort

Ten independently documented OnboardEU locations spanning all six documented defect classes (`Corrugation`, `Rail Joint`, `Broken Rail`, `Squat`, `Worn Frog`, `Slab-to-Ballast Transition`), with **9 unseen locations locked prior to HDF5 inspection** (`Y27_1545050` used only for development verification alongside `Y617_3285050`? No — `Y617_3285050` was the sole schema calibration file; **all `9` multi-class targets queued in `task-9390` are 100% uninspected held-out test locations!**):

- `Y27_1545050` (`Corrugation, 9 m`)
- `Y457_545050` (`Corrugation, 14 m`)
- `X1666_175050` (`Broken rail, medium, 2 spots 13.3 m apart`)
- `Y1066_1475050` (`Rail joint`, stitched corridor anchor `A`)
- `Y1066_1625050` (`Rail joint`, stitched corridor anchor `B`)
- `Y1066_1765050` (`Rail joint`, stitched corridor anchor `C`)
- `Y43_15050` (`Worn frog / switch`)
- `Y596_4325050` (`Squats`)
- `Y42_235050` (`Slab-to-ballast transition`)
*(Plus development schema sanity site `Y617_3285050`, reported separately as schema-dev only and excluded from held-out aggregates.)*

## 3. Fixed Preprocessing & Anti-Circular Rules

1. **Resampling & Units:** Decimate `4000 Hz -> 2000 Hz` using deterministic polyphase anti-aliasing (`scipy.signal.resample_poly(x, 1, 2)`), apply zero-phase 4th-order `500 Hz` Butterworth low-pass filter (`butter + sosfiltfilt`), convert `m/s^2 -> g` (`÷ 9.80665`), and subtract per-window mean (`DC removal` eliminating `+1 g` gravity bias).
2. **Spatial Binning & Standstill Gate:** Evaluate `1000`-sample (`0.50 s`) windows centered along uniform `0.50 m` track bins over `[-50 + 5, +50 - 5] m` (`edge_guard = 5.0 m`). Exclude standstill/near-stop bins where local window mean speed **`v < 1.5 m/s`** (`Y617` audit verified low-speed drop at `0.43 m/s`). Require a journey to retain `>= 60 m` of active motion (`>= 120` valid `0.5 m` bins) and nonzero coverage inside `|d| <= 5.0 m` and flanks `|d| >= 25.0 m`.
3. **Zero External Training or Tuning:** All supervised models (`Arm A1`, `Arm A2`) are fitted **exclusively on Rail-VIVID `Combined` Fold/Seed development splits** and SHA-256 frozen before reading held-out OnboardEU files. `Arm B` uses zero learned parameters (pure per-pass median/MAD standardization across active-motion bins without any label/position lookup).

## 4. Pre-Registered Model Arms

1. **`Arm A1` — Frozen `PCMC-2_perm5_base` Direct Channel-Mapped Stress Test (`6`-ch `RF18`):** Maps `(L_vz, R_vz, L_vz, R_vz, mean_vz, mean_vz)` in `g` onto frozen Rail-VIVID `6`-ch ensemble. Tests raw covariate shift & station mismatch explicitly.
2. **`Arm A2` — Frozen Matched Axle-Vertical `RF_Axle_Ch4` (`3`-feature `Ch4`):** Trained on Rail-VIVID `Back Axle` (`iqr, mad, entropy` in `g`) across all 9 `(fold, seed)` dev fits; evaluated symmetrically across `(left_acc_vz, right_acc_vz)` in `g`.
3. **`Arm B` — Per-Pass Self-Calibrated `PCMC-PhysNorm`:** Mean of clipped target-free within-pass robust $Z$-scores over `log(IQR_vz + 1e-4)` and `log(RMS_{250-450Hz} + 1e-4)` across `(L_vz, R_vz)`, smoothed with `±2.5 m` box filter (`5 m` window) on `0.5 m` grid.

## 5. Pre-Registered Primary Endpoints & Center-Bias Controls

1. **Primary Endpoint E1 (Within-Excerpt Discrimination, Midpoint-Bias Free):** Mean across journeys per site of window-level **ROC-AUC** separating annotated zone `|d| <= match_radius` vs far flanking baseline `|d| >= 25.0 m` (where `match_radius = 5.0 m` for isolated defects, `7.5 m` for `9–14 m` spans, `15.0 m` for multi-spot `X1666`). Random/midpoint-invariant chance `AUC = 0.500`.
2. **Primary Endpoint E2 (Top-1 Peak Localization Enrichment Above Analytical Uniform Null):** Top-1 argmax peak hit rate (`|d_peak| <= 5.0 m` or annotated span) minus the exact per-journey analytical uniform-chance expectation `L_target / L_valid_support`, tested at the **site level (`N = 9` independent unseen sites)** with exact paired sign-flip permutation test!
3. **Primary Endpoint E3 (Physical Defect-to-Flank Contrast Ratio):** Ratio of `p90(score)` in target zone vs `median(score)` in `|d| >= 25 m`.
4. **Corridor Stitching Sensitivity (`Y1066` 3-Joint Continuous Reconstruction):** Align `Y1066_1475050`, `Y1066_1625050`, `Y1066_1765050` onto unified journey timeline (`unixtime_seconds` + cumulative distance) and measure `K=3` multi-peak recovery across the three documented joints (`tol = 5.0 m`).

## 6. Stopping / Execution Rules

- **Single Held-Out Execution Rule:** Run `run_external_validation.py --mode execute` **strictly ONCE** after HDF5 downloads verify MD5. No hyperparameter, window size, smoothing radius, speed gate, or feature scaling adjustments are permitted after `--mode execute` touches the 9 held-out HDF5 files.
