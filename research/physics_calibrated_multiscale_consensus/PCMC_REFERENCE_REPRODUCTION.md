# PCMC Reference Reproduction (`PCMC_REFERENCE_FREEZE`)

## 1. Objective & Frozen Lineage
Phase A independently reproduces `CPRR-0_ref50` and `CPRR-1_c25` from parent campaign commit `769d57594e555cac303e57a99b82e06346dc332d` (`research/continuous_physics_referral_ranking`), verifies every dataset/waveform digest without modification, and reconciles all candidate-set vs full-grid evaluation discrepancies before any PCMC experimentation begins.

Verified SHA-256 hashes (matching `cprr_reference_50.json` and recorded in `configs/pcmc_reference_freeze.json`):
- `READY.json`: `1194ba6f5d7dc85ddb14f3c47fca29e3f3f7672032b9efab358f33b13c306aaa`
- `sites.csv`: `c7e079898333d7952a9eddfa9133081031da691dd20cd7ccd578f4b0f1ef7242`
- `windows.csv`: `20cdefe75706a689814b538860cb58ce70a31b126cd1903d729171cdb4d977ae`
- `runs.csv`: `33fd58970039d471a349f795351005e3bf62c576479ff77e2e0970eda4c577e9`
- `statistics/features.csv`: `a0e85f789c94f3f81bba6c74b4bfc0475d1b15dc7b521594a92647127824eb18`
- Prepared `2 kHz` waveforms: `20/20` runs verified bit-for-bit against `waveform_lineage.json`
- Peak coordinate discrepancy (`extract_continuous_peaks` fresh vs frozen CPRR candidate cache): `0.0 m` (`exact match`).

## 2. Exact Frozen Model & Spatial Parameters
- **Features & Exact Column Order (`ROBUST18_COLS_ORDERED`)**:
  `channel1..6_iqr`, `channel1..6_mad`, `channel1..6_entropy` (stat-grouped, 18 features total).
- **Random Forest (`make_rf`)**: `n_estimators=128`, `min_samples_leaf=4`, `max_depth=12`, `class_weight="balanced_subsample"`, `max_features="sqrt"`, `folds=(1,2,3)`, `seeds=(42,43,44)`.
- **Soft-Ambiguity Supervision**: Training windows with `site_distance_m in (6.0, 10.0]` m belonging to valid outer-train `site_id`s are assigned `label=1` with `sample_weight=0.5`.
- **Spatial Map & Selector**: `_local_scores(..., raw_weight=0.5)` followed by `box` smoothing `radius_m=10.0` on a `0.5 m` continuous grid inside connected common-observed `5 m` support (`support_components`), strictly `>20.0 m` NMS referral spacing, `5.0 m` inclusive matching tolerance, `budget=3`.

## 3. Reconciled Reference Table & Technical Explanations

From `evidence/phase_a_reproduction.csv`:

| Configuration | Scope | Full Grid (0.5 m) Greedy / Exact | Peak Pool (No Scaffold) | Peak Pool + Support Scaffold | Peak-Scaff MAE (m) |
|---|---|---:|---:|---:|---:|
| `CPRR-0_ref50` | `outer_val_k1` | 21/27 (exact 21) | 21/27 (exact 21) | 21/27 (exact 21) | 1.4850 |
| `CPRR-0_ref50` | `outer_val_k3` | 27/27 (exact 27) | 27/27 (exact 23) | 27/27 (exact 23) | 1.4524 |
| `CPRR-0_ref50` | `train_inner_oof_k3` | **274/585 (exact 273)** | **276/585 (exact 276)** | **276/585 (exact 276)** | 2.0100 |
| `CPRR-0_ref50` | `train_inner_oof_k5` | 386/585 (exact 386) | 393/585 (exact 395) | 393/585 (exact 395) | 2.0909 |
| `CPRR-0_ref50` | `test_primary_1pass_k3_t5` | **50/81 (exact 48)** | 50/81 (exact 50) | **50/81 (exact 50)** | **2.5754** |
| `CPRR-0_ref50` | `test_1pass_k1_t5` | 23/81 (exact 23) | 23/81 (exact 23) | 23/81 (exact 23) | 2.5130 |
| `CPRR-0_ref50` | `test_1pass_k3_t10` | 52/81 (exact 52) | 52/81 (exact 52) | 52/81 (exact 52) | 2.6761 |
| `CPRR-0_ref50` | `test_1pass_k3_t15` | 55/81 (exact 53) | 55/81 (exact 55) | 55/81 (exact 55) | 3.1257 |
| `CPRR-0_ref50` | `test_1pass_k5_t5` | 65/81 (exact 66) | 63/81 (exact 61) | 63/81 (exact 61) | 2.3854 |
| `CPRR-1_c25` | `outer_val_k1` | 21/27 (exact 21) | 21/27 (exact 21) | 21/27 (exact 21) | 1.4889 |
| `CPRR-1_c25` | `outer_val_k3` | 27/27 (exact 27) | 27/27 (exact 24) | 27/27 (exact 24) | 1.4087 |
| `CPRR-1_c25` | `train_inner_oof_k3` | 274/585 (exact 273) | 278/585 (exact 278) | 278/585 (exact 278) | 1.9329 |
| `CPRR-1_c25` | `test_primary_1pass_k3_t5` | 50/81 (exact 48) | 50/81 (exact 50) | **50/81 (exact 50)** | **2.4606*** |

\*Note on `CPRR-1_c25` (`277/585` & `2.4511 m` vs `278/585` & `2.4606 m`): `extract_continuous_peaks(..., refine_centroid_m=2.5)` moves `chainage_m` to the score-squared local centroid while keeping `probability` equal to the original local maximum height (`278/585` OOF, `2.4606 m` test MAE). In `cprr/candidates.py`, `det_soft_box10` re-sampled `gp10(centroid_x)` at the shifted coordinate, breaking near-ties slightly differently (`277/585` OOF in `phase_j_dev_ladder.csv`, and verified exact `50/81`, `2.4511 m` test MAE on `f*_test_box10_local_max_c25.pkl`). Both variants are strictly documented so neither is conflated.

### Reconciliation 1: Full-Grid vs Peak-Scaffold Exact Selection
Why does `exact_additive` produce **27/27** (`outer_val_k3`) and **48/81** (`test_primary`) on the full `0.5 m` grid, whereas `box10_local_max` peak-pool yields **23/27** (`outer_val_k3`) / **24/27** (`CPRR-1_c25` raw-peak, **27/27** under `det_soft_box10`) and **50/81** (`test_primary`)?
1. On the full `0.5 m` grid, `exact_additive` can sacrifice one tall local maximum to pick **two elevated shoulder points on opposite sides of the `>20 m` spacing exclusion boundary** (`x - 10.5 m` and `x + 10.5 m`), yielding higher additive grid probability (`p_left + p_right > p_peak`) while shifting referrals onto uncentered peak shoulders — hurting 5 m test localization (`50 -> 48/81`).
2. Restricting the candidate set to **extracted local maxima** (`extract_continuous_peaks`) eliminates shoulder-splitting by construction, aligning greedy and exact selection on test (`50/81 greedy == 50/81 exact`) and improving test MAE (`2.7046 m -> 2.5754 m`).
3. On `outer_val_k3` (which contains sparse runs with fewer distinct candidate clusters), removing non-peak grid points leaves exact optimization fewer degenerate shoulder combinations to place near secondary validation sites (`27 -> 23`), whereas centroid refinement restores exact validation coverage (`24/27` on peak height; `27/27` on `det_soft_box10`).

### Reconciliation 2: `274/585` vs `276/585` Development OOF Reference
- **Why did `phase_a_reproduction.csv` (CPRR Phase A) report `274/585` greedy (`273/585` exact) while `phase_c_extraction_dev.csv` and `phase_j_dev_ladder.csv` reported `276/585` greedy (`276/585` exact)?**
  - Evaluating `sites_tr` vs all `9` `sites` gives **identical** denominators (`585`) and identical counts (`274` full-grid, `276` peak-pool) because `train_oof` already covers only outer-train segments!
  - The entire `274` -> `276` difference comes from **evaluating on the unpruned `0.5 m` grid (`274/585` greedy, `273/585` exact) vs the `box10_local_max` peak pool (`276/585` greedy, `276/585` exact)** because pruning shoulder bins prevents `>20 m` suppression from crowding out adjacent lower-amplitude true sites.
- Consequently, all PCMC experiments evaluate **peak pools with full `support_scaffold`** (to preserve exact connected-component `EventScorer` denominators across folds) and record the exact extractor pool alongside every metric.
