# Exploratory Robustness Stress Evaluation: Multi-Fold Full TRACK-OT++ (Local Review)

**Date:** 01 December 2026  
**Scope Disclosure:** **Exploratory inspected folds and synthetic stresses.** Evaluation reuses saved checkpoints, frozen validation calibration, and held-out test cohorts from commit `13f1342` in pure single-precision FP32 (`autocast: false`, `dtype: torch.float32`). Physical correspondence remains unvalidated (`physical_alignment_validated: false`); no physical ground truth was invented, no provenance checks were bypassed, and no models were refitted.  
**Hardware:** NVIDIA GeForce RTX 5070 Laptop GPU (`8151 MiB` total VRAM, CUDA `12.8`, PyTorch `2.12.0.dev20260408+cu128`)  

---

## 1. Preflight & Exact-Source Recovery Summary

- **CUDA / Disk:** `NVIDIA GeForce RTX 5070 Laptop GPU`; `C:` drive had `80.53 GB` free. Raw `E:\Rail-VIVID` was not mounted, while prepared data (`model_training/artifacts/railvivid_v1`) and DINOv2 vision cache (`278cf8c9dd03df3b88ae`, `embeddings.npy` `[100408, 384]`, `patches.npy` `[100408, 256, 384]`) passed SHA-256 verification.
- **Zero-Shift Preservation:** All 9 `evaluations/test_clean` directories passed `READY.json` SHA-256 verification untouched.
- **Runs 2–9 (HEAD `13f1342`):** `fold2_s42`, `fold3_s42`, `fold1_s43`, `fold2_s43`, `fold3_s43`, `fold1_s44`, `fold2_s44`, `fold3_s44` matched HEAD `13f1342` (`track_ot_source_hash = 81c207bcaa8fae282dc82e950fa09d04d9fe4728f1f2e85c864dc99f788caaa3`) and completed `python -m track_ot robustness` directly (`64/64` stress directories `READY.json` verified).
- **Run 1 (`track_ot_pp_fold1_full_s42`) — Isolated `eb92082` Recovery:**
  - At HEAD `13f1342`, `fold1_s42` cleanly failed provenance (`rc=2`, `ArtifactError: Evaluation source/config/data/cache differs from training`), recorded in [`failures/track_ot_pp_fold1_full_s42.json`](failures/track_ot_pp_fold1_full_s42.json).
  - Recovered using an isolated clean export of its exact matching committed source `eb9208293ccb8b721255b47f3ce5ac305beecd9c` (`source_fingerprint = 66d82081da6fd05ff685cacd6852116a047b44e2c454c8bfb77f5204b8595491`, `identity_match = True` for `5a2fe1ec28bfa7ff05d4351642b2e65cfb33ba53597ca0e5c0b9093108996ce5`) with the existing absolute config `artifacts/plans/multifold_full/configs/track_ot_pp_fold1_full_s42.json` and original `best.pt` (`e1b0fe1b...`).
  - All 8 stress evaluations (`evaluate --stress <case>`) completed with exit code `0`, `READY.json` (`6/6`) verified, and published atomically via `os.replace` (`state=published`) without staging collisions.

**Verification Check:** `81 / 81` evaluation directories (`9 runs x 9 conditions`) verified with intact `READY.json` SHA-256 digests (`test_clean` preserved).

---

## 2. Recovered Fold 1 Seed 42 Results (`track_ot_pp_fold1_full_s42`, Exploratory)

Cohort: `567` supervised windows, `57` positive windows (`abbec2fb73608f24...`), evaluated distance: `1.142845 km`, frozen validation threshold: `0.886147`, `physical_alignment_validated: false`.

| Condition | Publish State | Verified | Time (s) | AP | ROC-AUC | F1 | Window Hits (TP / Pos, FP) | Events (TP / 9, FA) | Distance (km) | FA / km |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` (0 m, preserved) | `published_preserved` | 6/6 | — | 0.6281 | 0.9093 | 0.1875 | 6 / 57 (`fp=1`, total `7`) | 1 / 9, FA=1 | 1.1428 | 0.8750 |
| `shift_minus15` (-15 m) | `published` | 6/6 | 45.4 | 0.3821 | 0.8863 | 0.0000 | 0 / 57 (`fp=0`, total `0`) | 0 / 9, FA=0 | 1.1428 | 0.0000 |
| `shift_minus10` (-10 m) | `published` | 6/6 | 44.0 | 0.3568 | 0.8900 | 0.0000 | 0 / 57 (`fp=0`, total `0`) | 0 / 9, FA=0 | 1.1428 | 0.0000 |
| `shift_minus5` (-5 m) | `published` | 6/6 | 46.1 | 0.5434 | 0.8951 | 0.0339 | 1 / 57 (`fp=1`, total `2`) | 1 / 9, FA=1 | 1.1428 | 0.8750 |
| `shift_plus5` (+5 m) | `published` | 6/6 | 46.4 | 0.6580 | 0.9187 | 0.2188 | 7 / 57 (`fp=0`, total `7`) | 1 / 9, FA=1 | 1.1428 | 0.8750 |
| `shift_plus10` (+10 m) | `published` | 6/6 | 47.4 | 0.6566 | 0.9228 | 0.1905 | 6 / 57 (`fp=0`, total `6`) | 1 / 9, FA=0 | 1.1428 | 0.0000 |
| `shift_plus15` (+15 m) | `published` | 6/6 | 60.0 | 0.6121 | 0.9200 | 0.0345 | 1 / 57 (`fp=0`, total `1`) | 1 / 9, FA=0 | 1.1428 | 0.0000 |
| `missing_vision` | `published` | 6/6 | 57.5 | 0.4488 | 0.9125 | 0.0000 | 0 / 57 (`fp=0`, total `0`) | 0 / 9, FA=0 | 1.1428 | 0.0000 |
| `missing_vibration` | `published` | 6/6 | 46.6 | 0.2710 | 0.7933 | 0.0000 | 0 / 57 (`fp=0`, total `0`) | 0 / 9, FA=0 | 1.1428 | 0.0000 |

*(Recovery total runtime across the 8 conditions: `393.26s` / `6.55 min`.)*

---

## 3. Complete 9-Run Aggregate Summary (3 Folds $\times$ 3 Seeds, Exploratory)

| Condition | Test AP (Mean $\pm$ Std) | Test ROC-AUC (Mean $\pm$ Std) | Window F1 (Mean $\pm$ Std) | Event Recall (Mean $\pm$ Std) | False Alarms / km (Mean $\pm$ Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean` (0 m, preserved) | $0.3250 \pm 0.1495$ | $0.7792 \pm 0.1258$ | $0.0931 \pm 0.1153$ | $0.0864 \pm 0.1214$ | $0.8955 \pm 1.1764$ |
| `shift_minus15` | $0.2873 \pm 0.0989$ | $0.7761 \pm 0.1066$ | $0.0335 \pm 0.0665$ | $0.0123 \pm 0.0370$ | $0.3582 \pm 0.7288$ |
| `shift_minus10` | $0.2801 \pm 0.0947$ | $0.7721 \pm 0.1112$ | $0.0335 \pm 0.0665$ | $0.0123 \pm 0.0370$ | $0.3582 \pm 0.7288$ |
| `shift_minus5` | $0.3031 \pm 0.1230$ | $0.7724 \pm 0.1196$ | $0.0373 \pm 0.0653$ | $0.0370 \pm 0.0786$ | $0.6754 \pm 0.7619$ |
| `shift_plus5` | $0.3425 \pm 0.1682$ | $0.7842 \pm 0.1275$ | $0.1523 \pm 0.1763$ | $0.0864 \pm 0.1214$ | $0.8699 \pm 1.0041$ |
| `shift_plus10` | $0.3373 \pm 0.1778$ | $0.7749 \pm 0.1289$ | $0.1623 \pm 0.1983$ | $0.1111 \pm 0.1242$ | $0.5066 \pm 0.9124$ |
| `shift_plus15` | $0.3237 \pm 0.1705$ | $0.7600 \pm 0.1297$ | $0.1434 \pm 0.2046$ | $0.0741 \pm 0.0962$ | $0.6498 \pm 1.0304$ |
| `missing_vision` | $0.2695 \pm 0.1018$ | $0.7693 \pm 0.0966$ | $0.0335 \pm 0.0665$ | $0.0123 \pm 0.0370$ | $0.3582 \pm 0.7288$ |
| `missing_vibration` | $0.1520 \pm 0.0753$ | $0.6473 \pm 0.0763$ | $0.0335 \pm 0.0665$ | $0.0123 \pm 0.0370$ | $0.3582 \pm 0.7288$ |

### Fold-Wise Mean Average Precision ($n = 3$ seeds per fold)

| Fold (3 seeds each) | `clean` | `-15 m` | `-10 m` | `-5 m` | `+5 m` | `+10 m` | `+15 m` | `missing_vision` | `missing_vibration` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 1 (`s42, s43, s44`) | 0.4382 | 0.2977 | 0.2811 | 0.3656 | 0.5226 | 0.5515 | 0.5396 | 0.3495 | 0.2501 |
| Fold 2 (`s42, s43, s44`) | 0.3280 | 0.3387 | 0.3261 | 0.3240 | 0.3057 | 0.2608 | 0.2394 | 0.1733 | 0.0957 |
| Fold 3 (`s42, s43, s44`) | 0.2088 | 0.2255 | 0.2331 | 0.2196 | 0.1993 | 0.1995 | 0.1922 | 0.2858 | 0.1103 |

---

## 4. Local Files (Uncommitted)

- Full 81-row summary CSV: [`robustness_summary.csv`](robustness_summary.csv)
- Fold 1 Seed 42 recovery details: [`fold1_s42_recovery.json`](fold1_s42_recovery.json) & [`fold1_s42_recovery.csv`](fold1_s42_recovery.csv)
- `task-4600` execution log & HEAD failure artifact: [`execution_log.json`](execution_log.json), [`failures/track_ot_pp_fold1_full_s42.json`](failures/track_ot_pp_fold1_full_s42.json)
- Per-condition evaluation directories: `model_training/artifacts/track_ot_multifold/track_ot_pp_fold{1,2,3}_full_s{42,43,44}/evaluations/test_<condition>/`
