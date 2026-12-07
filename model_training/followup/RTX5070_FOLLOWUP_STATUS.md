# Rail-VIVID Publication Follow-Up Ledger (RTX 5070 Training Host)

- **Branch:** `research/rail-vivid-followup` (started from `72705ebc380c86e2c047b4fbcca51ec92418e46b`)
- **Preserved Training Reference:** `model-training-track-ot-plus-plus` untouched at `12f871b902f157155e1362ed1a607a0e996730a6`
- **Hardware & Environment:** NVIDIA GeForce RTX 5070 Laptop GPU (`8151 MiB`), PyTorch `2.12.0.dev20260408+cu128` (`CUDA: True`), `torchvision 0.27.0.dev20260407+cu128`, `scikit-learn 1.9.1`
- **Local Roots Verified:**
  - Raw Rail-VIVID Media: `E:\Rail-VIVID`
  - Existing DINOv2 Cache: `model_training/artifacts/railvivid_v1/vision/278cf8c9dd03df3b88ae` (`READY.json`)
  - Local DR-Train Copy: `E:\DR_Train` (`5,500 + 5,500` accel `.mat` files, `1,651` total passes / `1,394` with `gps_data`, ~36.6% of canonical Zenodo)

---

## 1. Completed & Verified Experiments (`bounded-chainage-v1`)

| Experiment | Output Directory | Status | Key Verified Finding |
| :--- | :--- | :--- | :--- |
| **1a. DINOv2 Bounded Replay** | `vision_bounded_evidence/` | **FINISHED** | `90/90` rows match `12f871b` (`max_abs_diff = 0.0` on AP/Brier/ROC-AUC and `rf_weight`; `11` cutoffs differ between legacy `event_metrics` and `bounded-chainage-v1`). DINOv2-only AP `0.1280` -> `0.0725` on within-run bag reassignment; `late_fusion_val_selected` AP `0.4067` (`w*=1` Folds 1 & 3, `w*=0.75` Fold 2) vs RF `0.3957` (`0` hits at `<=1 FA/km`). |
| **1b. Fixed-Referral Replay** | `fixed_pass_evidence/` (re-verified) | **FINISHED** | `1,890` subset/budget/tolerance rows and `810` site summaries numerically match checked-in `fixed_pass_evidence` (`equals=True`). |
| **1c. Bounded Robustness Replay** | `bounded_robustness_evidence/` (re-verified) | **FINISHED** | `9` clean + `72` stress archives (`162` rows) numerically match checked-in `bounded_robustness_evidence` (`equals=True`). |
| **2a. Raw Camera Full vs. Lower Crop (CUDA ResNet18)** | `followup_camera_evidence/` | **FINISHED** | `6,959` unique frames embedded on CUDA (`embeddings.npz` kept local/unpushed, SHA-256 `7fb0f7d1...`). Under `bounded-chainage-v1`, `full_camera` clean AP `0.1143 -> 0.1001` reassigned (AUC `0.5466 -> 0.4740`); `lower_track_crop` (`x=[0.18,0.92], y=[0.48,1.0]`) drops to near-chance (AP `0.0948 -> 0.0887`, AUC `0.5034 -> 0.5096`). Both equal fusion (`0.2809`, `0.2723`) and `full_fusion_selected` (`0.3362`, `w=0.75`) underperform RF alone (`0.3957`); `lower_track_crop_fusion_selected` averages `0.3956` (`w=0.8889`). |
| **2b. Cone & Rail Masking Feasibility** | `followup_camera_evidence/cone_masking_feasibility.json` | **BLOCKED (Annotation Gap)** | Rail-VIVID contains zero pixel box/mask annotations for cones or rails. Direct inspection of Fold-1 training frames shows close-range cones (e.g., Site 6 cone at `x=0.87, y=0.55`) sit directly inside `lower_track_crop`, while distant switch defects (`y=0.25..0.32`) fall outside it. Strict vivid-orange HSV on Fold-1 training frames catches `6/107` (`5.6%`) near-site positives (`3/6` inside crop; `0` at Sites 7–8) with `6/100` (`6.0%`) false triggers on `>80m` negatives due to poles, switch targets, and autumn foliage. True cone removal remains pending independent training annotations. |
| **3a. 1-Site vs. 3-Site RF Calibration (RTX 5070 `sklearn 1.9.1`)** | `rf_multisite_5070_evidence/` | **FINISHED** | Holds test scores fixed between calibration arms (`test_ap = 0.4347` identical for both `one_site` and `three_sites`, `val_route_km` `0.6326 -> 1.2771`, `0/81` hits under `<=1 FA/km`). Slight AP shift vs checked-in `rf_multisite_evidence` (`0.4082`) reflects `RandomForestClassifier` version difference (`sklearn 1.7.1` vs `1.9.1`). |
| **4. DR-Train Section & Time-Blocked Check** | `dr_train_protocol_evidence/` | **FINISHED** | Extracted `1,647` valid passes across Regions `1–8` (`1,394` GPS-paired); excluded Region `4` (`82` passes, no layout CSV / no events). Discovered `LRV4306` (`1651.6 Hz`) vs `LRV4313` (`2048.0 Hz`) sampling discrepancy and harmonized spectral power to `[200, 750] / [0, 750] Hz`. On `all_verified_work` (`1,192` retained, `632` pos), `RF_200` drops from `0.9261` ROC-AUC / `0.9040` AP (`random_stratified`) to `0.7589 / 0.7115` (`section_blocked`), `0.6068 / 0.4151` (`time_blocked >= 2015-08`), and `0.5573 / 0.3178` (`section_and_time_blocked`). Direct Rail-VIVID camera transfer is not runnable (zero imagery + coarse 60-day region targets vs surveyed point sites). |

---

## 2. All-Fold TRACK-OT++ Ablation Status & Compute Ledger

Track ledger: `ablation_multifold_evidence/ablation_status_and_compute.csv` (`45` total cells = `3` folds × `3` seeds × `5` variants on identical split fingerprints and `278cf8c9dd03df3b88ae` vision cache):
- **Completed (`13/45`):**
  - All 9 published `full` runs (`fold{1,2,3}_full_s{42,43,44}`, mean `8.6` epochs, `4,338 s` train, `0.84 GB` peak VRAM, mean Test AP `0.3250`, bounded hits `5/81` at `0.78 FA/km`).
  - All 4 Fold 1 Seed 42 core ablations (`vibration`: `6` ep / `1,176.5 s` / `0.43 GB` / AP `0.5097`; `no_cross_run`: `6` ep / `1,813.3 s` / `0.31 GB` / AP `0.5199`; `generic_ot`: `12` ep / `4,303.4 s` / `0.47 GB` / AP `0.4933`; `no_drift`: `9` ep / `5,886.7 s` / `0.47 GB` / AP `0.4542`).
- **Actively Running (`1/45`, RTX 5070 PID `27404`):**
  - `track_ot_pp_fold2_vibration_s42` (`run_allfold_ablations.py` prioritizing Folds 2 & 3 Seed 42 fastest-first; Epoch `2` completed `164.4 s`, `337.7 s` train elapsed, `best Val AP 0.3001`, per-epoch resumable checkpoints preserved under `model_training/artifacts/track_ot_ablations_multifold/`).
- **Queued (`31/45`):** Remaining Folds 2–3 Seed 42 (`7` jobs) followed by Folds 1–3 Seeds 43–44 (`24` jobs) in the active runner queue.
