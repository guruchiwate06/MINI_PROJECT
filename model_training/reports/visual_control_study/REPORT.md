# Matched Visual-Control, Late-Fusion & Correspondence Negative-Control Study (Local Review)

**Date:** 01 December 2026  
**Scope Disclosure:** Exploratory matched-cohort evaluation on the three published Rail-VIVID paired splits (`c66b7fbb67e3fe83bdcf`, `e65a6d0218225393649e`, `0753246cb9b162e1b58e`) and existing RF runs (`fold{1,2,3}_rf_s{42,43,44}`) from commit `13f1342`. All existing published artifacts were preserved untouched and nothing was pushed externally.

---

## 1. Methodology, Provenance & Explicit Gaps

1. **Matched Checksums & Provenance Verification:**
   - **Vision Cache (`278cf8c9dd03df3b88ae`):** `frames.csv`, `embeddings.npy` `[100408, 384]`, `quality.npy` `[100408, 2]` verified against `READY.json`.
   - **Split Manifests:** SHA-256 verified for Fold 1 (`5122dae9...`, `8704` rows / `6972` train sup / `127` val / `680` test), Fold 2 (`d8953aaf...`, `6667` rows / `4486` train sup / `465` val / `800` test), Fold 3 (`8f88ca0f...`, `6336` rows / `3993` train sup / `493` val / `949` test).
   - **RF Checkpoints & Cohorts:** All 9 `forest.joblib` artifacts match `DONE.json` SHA-256 checksums, and all 9 `validation_predictions.csv` / `evaluations/test_clean/predictions.csv` cohorts match the paired split manifests in exact `window_id` order (`order_match=True`, `ap_diff=0.00e+00`, `auc_diff=0.00e+00`). *(Note: `predictions.csv` on disk has `\n` line endings from commit `fe6793c` line-ending normalization; restoring `\r\n` matches `provenance.json`'s `predictions_sha256` identically on all 9 runs.)*
2. **Visual Classifier & Late Fusion Protocol:**
   - Candidate-frame embeddings (`embeddings.npy`) pooled per manifest row by uniform mean (`384-D`, **zero coordinates/offsets as inputs**); separate `quality_only_control` pools `quality.npy` (`2-D`).
   - Train-only `StandardScaler` + `LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, solver="lbfgs")` fit strictly on `train` known labels (`label in [0, 1]`, converging in `400`, `379`, and `389` iterations on Folds 1–3 for DINOv2 and `3`, `8`, `7` iterations for quality).
   - Score temperature fit strictly on `validation` via `railvivid.metrics.fit_temperature`; calibrated probabilities `expit(logit / T)`.
   - Late fusion weight grid `w in [1.0, 0.75, 0.5, 0.25, 0.0]` selected by validation AP (ties favor RF), plus fixed `50:50` mixture (`w = 0.5`).
3. **Explicit Gaps Reported Without Bypass or Fabrication:**
   - **`cbd4e6a` & `bounded-chainage-v1`:** Commit `cbd4e6a` and `bounded-chainage-v1` do **not** exist in local git history or on `origin`. We therefore used the workspace evaluator rule `railvivid.metrics.event_metrics` (`tolerance_m=10.0`, `merge_gap_m=5.0`) + validation-only `<= 1.0 FA/km` `select_threshold`, alongside the archived RF `max_f1` policy from `calibration.json` for transparent distinction.
   - **Raw Images & Cone Masking:** Drive `E:\` (`E:\Rail-VIVID`) is not mounted and HuggingFace cache (`C:\Users\Thrill3r\.cache\huggingface\hub\datasets--atharva1305--Rail-VIVID`) contains only `refs\main`. Raw images are unavailable on this machine, so **true training-only cone masking is left pending**. Full-image DINOv2 vectors are never represented as cone-masked.

---

## 2. Clean Held-Out Test Results Per Fold & Seed (`railvivid.metrics.event_metrics`)

All models below (except `rf_vibration_archived_maxf1`) use the validation-only `<= 1.0 FA/km` budget rule (`select_threshold`). All rows share exact test cohorts (`Fold 1`: 567 obs / 57 pos / `1.1428 km`; `Fold 2`: 687 obs / 56 pos / `1.5511 km`; `Fold 3`: 828 obs / 59 pos / `1.5836 km`; `9` covered site traversals per fold).

### A. RF Baseline & Visual Controls (Folds 1–3 $\times$ Seeds 42–44)

| Fold | Seed | Model | Rule / Weight | Val Thresh | Test AP | Test Brier | Test ROC-AUC | Events (TP/9, FA) | FA / km |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 42 | `rf_vibration_archived_maxf1` | `max_f1` (`w=1`) | 0.2309 | 0.5114 | 0.0781 | 0.9228 | 6/9, FA=27 | 23.625 |
| 1 | 43 | `rf_vibration_archived_maxf1` | `max_f1` (`w=1`) | 0.2070 | 0.4974 | 0.0800 | 0.9044 | 7/9, FA=26 | 22.750 |
| 1 | 44 | `rf_vibration_archived_maxf1` | `max_f1` (`w=1`) | 0.2384 | 0.5155 | 0.0801 | 0.9081 | 8/9, FA=26 | 22.750 |
| 2 | 42 | `rf_vibration_archived_maxf1` | `max_f1` (`w=1`) | 0.8635 | 0.4635 | 0.0820 | 0.8630 | 0/9, FA=0 | 0.000 |
| 2 | 43 | `rf_vibration_archived_maxf1` | `max_f1` (`w=1`) | 0.4600 | 0.4710 | 0.0830 | 0.8590 | 7/9, FA=21 | 13.539 |
| 2 | 44 | `rf_vibration_archived_maxf1` | `max_f1` (`w=1`) | 0.2977 | 0.4113 | 0.0852 | 0.8518 | 9/9, FA=30 | 19.341 |
| 3 | 42 | `rf_vibration_archived_maxf1` | `max_f1` (`w=1`) | 0.5583 | 0.2191 | 0.0682 | 0.8014 | 3/9, FA=13 | 8.209 |
| 3 | 43 | `rf_vibration_archived_maxf1` | `max_f1` (`w=1`) | 0.5776 | 0.2466 | 0.0661 | 0.8299 | 3/9, FA=13 | 8.209 |
| 3 | 44 | `rf_vibration_archived_maxf1` | `max_f1` (`w=1`) | 0.5525 | 0.2251 | 0.0693 | 0.8075 | 3/9, FA=16 | 10.104 |
| **1–3** | **All** | **RF (`val_le1_fa_km`)** | `<=1 FA/km` (`w=1`) | *varies* | **0.3957** | **0.0769** | **0.8609** | **0/9** *(except F2 s44: 3/9, FA=15)* | **1.0745** *(mean)* |
| 1 | 42–44 | `vision_only_dinov2` | `<=1 FA/km` | >1.000 | 0.2004 | 0.1445 | 0.7883 | 0/9, FA=0 | 0.000 |
| 2 | 42–44 | `vision_only_dinov2` | `<=1 FA/km` | >1.000 | 0.1003 | 0.2397 | 0.5960 | 0/9, FA=0 | 0.000 |
| 3 | 42–44 | `vision_only_dinov2` | `<=1 FA/km` | >1.000 | 0.0834 | 0.1562 | 0.5608 | 0/9, FA=0 | 0.000 |
| 1 | 42–44 | `quality_only_control` | `<=1 FA/km` | 0.5063 | 0.0775 | 0.2502 | 0.3886 | 0/9, FA=0 | 0.000 |
| 2 | 42–44 | `quality_only_control` | `<=1 FA/km` | >1.000 | 0.1464 | 0.2693 | 0.5219 | 0/9, FA=0 | 0.000 |
| 3 | 42–44 | `quality_only_control` | `<=1 FA/km` | >1.000 | 0.1049 | 0.3795 | 0.5965 | 0/9, FA=0 | 0.000 |

### B. Late Fusion Per Fold & Seed (Val-Selected $w^*$ vs Fixed 50:50, Under `val_le1_fa_km`)

| Fold | Seed | RF Only AP | Val-Selected $w^*$ | `late_fusion_val_selected` AP / Brier / AUC | Events / FA | `late_fusion_50_50` AP / Brier / AUC | Events / FA |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 42 | 0.5114 | **1.00** | 0.5114 / 0.0781 / 0.9228 | 0/9, FA=0 | 0.4014 / 0.0919 / 0.8886 | 1/9, FA=1 (`0.875/km`) |
| 1 | 43 | 0.4974 | **1.00** | 0.4974 / 0.0800 / 0.9044 | 0/9, FA=0 | 0.3858 / 0.0923 / 0.8847 | 0/9, FA=1 (`0.875/km`) |
| 1 | 44 | 0.5155 | **1.00** | 0.5155 / 0.0801 / 0.9081 | 0/9, FA=0 | 0.4066 / 0.0927 / 0.8854 | 0/9, FA=0 |
| 2 | 42 | 0.4635 | **0.75** | **0.4889** / 0.0969 / 0.8570 | 0/9, FA=0 | 0.4801 / 0.1282 / 0.8240 | 0/9, FA=0 |
| 2 | 43 | 0.4710 | **0.75** | **0.4843** / 0.0981 / 0.8537 | 0/9, FA=0 | 0.4659 / 0.1292 / 0.8183 | 0/9, FA=0 |
| 2 | 44 | 0.4113 | **0.75** | **0.4723** / 0.1001 / 0.8468 | 0/9, FA=0 | 0.4459 / 0.1308 / 0.8135 | 0/9, FA=0 |
| 3 | 42 | 0.2191 | **1.00** | 0.2191 / 0.0682 / 0.8014 | 0/9, FA=0 | 0.1511 / 0.0839 / 0.7205 | 0/9, FA=0 |
| 3 | 43 | 0.2466 | **1.00** | 0.2466 / 0.0661 / 0.8299 | 0/9, FA=0 | 0.1628 / 0.0828 / 0.7361 | 0/9, FA=0 |
| 3 | 44 | 0.2251 | **1.00** | 0.2251 / 0.0693 / 0.8075 | 0/9, FA=0 | 0.1590 / 0.0844 / 0.7259 | 0/9, FA=0 |

---

## 3. Inference-Time Feature-Bag Reassignment Control (Within-Run Circular Shift)

Complete camera feature bags were circularly shifted within each test run over chainage-ordered rows by $k = \lfloor N/2 \rfloor$ (`0.498`–`0.500` of run length, zero self-mappings, exact bag multiset preserved, exact RF probabilities/labels/coverage preserved):
- **Displacement Quantiles (m):**
  - **Fold 1:** `min=124.57`, `p25=192.07`, `median=192.82`, `mean=205.70`, `p75=237.45`, `p90=255.67`, `max=256.25`
  - **Fold 2:** `min=255.77`, `p25=256.54`, `median=257.49`, `mean=257.39`, `p75=258.17`, `p90=258.57`, `max=258.98`
  - **Fold 3:** `min=186.87`, `p25=287.90`, `median=297.68`, `mean=291.78`, `p75=308.07`, `p90=317.76`, `max=321.07`

| Model (Clean vs Reassigned-Bag on Test) | Clean AP | Reassigned AP | $\Delta$ AP (Mean $\pm$ Std) | Clean ROC-AUC | Reassigned ROC-AUC | $\Delta$ ROC-AUC | $\Delta$ Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vision_only_dinov2` | 0.1280 | 0.0725 | **$-0.0555 \pm 0.0569$** | 0.6484 | 0.4300 | **$-0.2184 \pm 0.1994$** | $+0.0450 \pm 0.0514$ |
| `quality_only_control` | 0.1096 | 0.0858 | $-0.0238 \pm 0.0278$ | 0.5023 | 0.4501 | $-0.0522 \pm 0.0881$ | $+0.0092 \pm 0.0137$ |
| `late_fusion_50_50` | 0.3398 | 0.2267 | **$-0.1131 \pm 0.1274$** | 0.8108 | 0.6279 | **$-0.1829 \pm 0.1697$** | $+0.0189 \pm 0.0208$ |
| `late_fusion_val_selected` | 0.4067 | 0.3974 | $-0.0094 \pm 0.0147$ | 0.8591 | 0.8559 | $-0.0032 \pm 0.0049$ | $+0.0004 \pm 0.0006$ |
| *(Fold 2 subset where $w^*=0.75$)* | *0.4818* | *0.4537* | *$-0.0282 \pm 0.0084$* | *0.8525* | *0.8429* | *$-0.0096 \pm 0.0012$* | *$+0.0013 \pm 0.0000$* |

---

## 4. Matched Robustness Deltas (`64/72 HEAD 13f1342` & `72/72` Including Recovered `fold1_s42`)

Using the archived `track_ot` `railvivid.metrics.event_metrics` rule (`tolerance_m=10.0, merge_gap_m=5.0`), relative to each run's preserved zero-shift `test_clean`:

| Condition | 64/72 (`n=8`) $\Delta$ AP | 64/72 $\Delta$ ROC-AUC | 64/72 $\Delta$ FA/km | 72/72 (`n=9`) $\Delta$ AP | 72/72 $\Delta$ ROC-AUC | 72/72 $\Delta$ Event Recall | 72/72 $\Delta$ FA/km |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `shift_minus15` | $-0.0116 \pm 0.0636$ | $-0.0006 \pm 0.0359$ | $-0.4951 \pm 1.3879$ | $-0.0377 \pm 0.0982$ | $-0.0031 \pm 0.0344$ | $-0.0741 \pm 0.0962$ | $-0.5373 \pm 1.3044$ |
| `shift_minus10` | $-0.0166 \pm 0.0679$ | $-0.0056 \pm 0.0434$ | $-0.4951 \pm 1.3879$ | $-0.0449 \pm 0.1060$ | $-0.0071 \pm 0.0408$ | $-0.0741 \pm 0.0962$ | $-0.5373 \pm 1.3044$ |
| `shift_minus5` | $-0.0141 \pm 0.0426$ | $-0.0058 \pm 0.0272$ | $-0.2475 \pm 0.7323$ | $-0.0219 \pm 0.0463$ | $-0.0067 \pm 0.0256$ | $-0.0494 \pm 0.0807$ | $-0.2200 \pm 0.6899$ |
| `shift_plus5` | $+0.0160 \pm 0.0636$ | $+0.0045 \pm 0.0326$ | $-0.0288 \pm 0.4096$ | $+0.0176 \pm 0.0596$ | $+0.0050 \pm 0.0306$ | $+0.0000 \pm 0.0962$ | $-0.0256 \pm 0.3833$ |
| `shift_plus10` | $+0.0103 \pm 0.1034$ | $-0.0065 \pm 0.0507$ | $-0.3281 \pm 0.9900$ | $+0.0123 \pm 0.0969$ | $-0.0042 \pm 0.0479$ | $+0.0247 \pm 0.0741$ | $-0.3889 \pm 0.9438$ |
| `shift_plus15` | $+0.0006 \pm 0.1150$ | $-0.0229 \pm 0.0632$ | $-0.1670 \pm 1.0909$ | $-0.0012 \pm 0.1077$ | $-0.0192 \pm 0.0602$ | $-0.0123 \pm 0.0869$ | $-0.2456 \pm 1.0474$ |
| `missing_vision` | $-0.0400 \pm 0.1443$ | $-0.0115 \pm 0.0792$ | $-0.4951 \pm 1.5108$ | $-0.0554 \pm 0.1428$ | $-0.0099 \pm 0.0743$ | $-0.0741 \pm 0.1361$ | $-0.5373 \pm 1.4189$ |
| `missing_vibration` | **$-0.1499 \pm 0.1089$** | **$-0.1338 \pm 0.1301$** | $-0.4951 \pm 1.3879$ | **$-0.1730 \pm 0.1230$** | **$-0.1318 \pm 0.1219$** | $-0.0741 \pm 0.0962$ | $-0.5373 \pm 1.3044$ |

---

## 5. Local Files (Uncommitted)

- Study Runner: [`model_training/scripts/run_visual_control_study.py`](../../scripts/run_visual_control_study.py)
- Robustness Delta Aggregator: [`model_training/scripts/summarize_robustness_deltas.py`](../../scripts/summarize_robustness_deltas.py)
- Visual Study Tables: [`clean_vs_models_per_fold_seed.csv`](clean_vs_models_per_fold_seed.csv), [`feature_bag_reassignment_per_fold_seed.csv`](feature_bag_reassignment_per_fold_seed.csv), [`feature_bag_reassignment_deltas.csv`](feature_bag_reassignment_deltas.csv), [`provenance_and_diagnostics.json`](provenance_and_diagnostics.json)
- Robustness Delta CSV: [`../robustness_stress/robustness_matched_deltas_81.csv`](../robustness_stress/robustness_matched_deltas_81.csv)
