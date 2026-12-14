# Baseline `CPRR_REFERENCE_50` Reproduction & Audit (Phase A)

## 1. Frozen Baseline Definition (`CPRR_REFERENCE_50`)

- **Model (`rf18_softambig`):** `RandomForestClassifier(n_estimators=128, min_samples_leaf=4, max_depth=12, class_weight="balanced_subsample", random_state=seed)` trained strictly on outer `train` splits with `18` robust + spectral features (`channel{1..6}_iqr, channel{1..6}_mad, channel{1..6}_entropy`) and Gaussian-proxy soft positive weighting (`label = 1, weight = 0.5`) across `[6.0, 10.0] m` ambiguity-buffer windows near training sites.
- **Spatial Processing (`cont_box10`):** Window-level `_local_scores(p, pos, components, raw_weight=0.5)` evaluated unquantized onto `0.5 m` grids inside common observed `5 m` support intervals using a uniform `±10.0 m` boxcar kernel (`clip [0, 1]`).
- **Referral Selection & Matching:** Greedy `> 20.0 m` spacing (`budget = 3`), `5.0 m` inclusive physical target matching tolerance (`EventScorer`).
- **Frozen Lineage & Config:** [cprr_reference_50.json](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_cprr/research/continuous_physics_referral_ranking/configs/cprr_reference_50.json).

---

## 2. Bit-Exact Reproduction Verification

Source evidence: [phase_a_reproduction.csv](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_cprr/research/continuous_physics_referral_ranking/evidence/phase_a_reproduction.csv).

| Benchmark / Split | Workload | Reproduced Hits / Range | Opportunities / Rate | Historical Benchmark Reference | Parity Status |
| --- | --- | --- | --- | --- | --- |
| **Primary (`test`)** | `1 pass, K=3, tol=5m, >20m NMS, greedy` | **`50`** | `81` (`61.73%`) | `50/81` | **EXACT MATCH** |
| **Primary Exact (`test`)** | `1 pass, K=3, tol=5m, exact MILP` | **`48`** | `81` (`59.26%`) | `48/81` | **EXACT MATCH** |
| **`tol = 10 m` (`test`)** | `1 pass, K=3, tol=10m` | **`52`** | `81` (`64.20%`) | `52/81` | **EXACT MATCH** |
| **`tol = 15 m` (`test`)** | `1 pass, K=3, tol=15m` | **`55`** | `81` (`67.90%`) | `55/81` | **EXACT MATCH** |
| **Multi-pass (`test`)** | `2 passes, K=3, tol=5m` | **`56`** | `81` (`69.14%`) | `56/81` | **EXACT MATCH** |
| **Support Origin Sweep (`test`)** | `support_origin_m in {0.0, 1.0, 2.0, 2.5, 3.5}` | **`50 .. 50`** (`0` swing) | `81` | `50 .. 50` | **EXACT MATCH** |
| **LOSO vs. `rf18_lts`** | Drop each `site_id 1..9` | **`0 .. +7`** (`0` neg!) | `9` LOSO subsets | `[0, +7]` | **EXACT MATCH** |
| `outer_val K=1` (Dev) | `1 pass, K=1` | **`21`** | `27` (`77.78%`) | `21/27` | **EXACT MATCH** |
| `outer_val K=3` (Dev) | `1 pass, K=3, greedy & exact` | **`27` / `27`** | `27` (`100.0%`) | `27/27` | **EXACT MATCH** |
| `train_inner_oof K=3` (Dev) | `5 sites/fold, K=3, greedy / exact` | **`274` / `273`** | `585` (`46.84%`) | `274/585` | **EXACT MATCH** |

---

## 3. Critical Phase A Forensic Discovery: Feature Column Ordering Sensitivity

During independent reconstruction from raw features (`model_training/cprr/core.py`), ordering the `18` scalar columns by channel (`ch1_iqr, ch1_mad, ch1_ent, ch2_iqr, ...`: `ROBUST18_COLS`) instead of by statistic (`ch1..6_iqr, ch1..6_mad, ch1..6_ent`: `ROBUST18_COLS_ORDERED`) altered `RandomForestClassifier(random_state=seed)` PRNG column subsampling at tree splits and shifted primary recovery from **`50/81` down to `45/81`** (`outer_val K=1: 21 -> 18/27`, `val K=3 exact: 27 -> 23/27`, while `train_inner_oof` shifted `274 -> 278/585`).

- **Lesson recorded:** Reproducing `CPRR_REFERENCE_50` bit-for-bit requires `ROBUST18_COLS_ORDERED` matching `window_waveform_scalars.pkl`. Simultaneously, this `5`-hit variance from column permutation underscores why an explicit candidate-level physics/morphology ranker must stabilize beyond raw tree column-subsampling variance.
