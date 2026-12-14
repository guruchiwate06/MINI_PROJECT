# CPRR Leakage Prevention & Audit (Phase I)

## 1. Structural Leakage Risks & Mitigations Verified in Code

| Potential Leakage Vector | Risk Description | Enforced Structural Mitigation | Verification Status |
| --- | --- | --- | --- |
| **1. In-sample Detector Score Leakage** | Training a ranker on candidates whose `det_soft_box10` was predicted by an RF/TCN fitted on those same training sites. | Every `train_oof` window score comes strictly from `inner_partitions` out-of-fold models where the window's physical site AND traversal run were held out (`±20 m` guard stripped). | **Enforced & Tested** ([test_cprr.py](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_cprr/model_training/rail_care/test_cprr.py)) |
| **2. Same-Site / Overlapping-Run Ranker CV Leakage** | Random or run-only K-fold on `train_oof` allows candidates from the same physical site (another run) into both ranker train & validation. | `run_double_disjoint_dev_eval` evaluates `inner_fold = k` **only** via models fitted on its bitwise complement **`inner_fold = 3 - k`**, sharing **ZERO runs AND ZERO physical sites** with `k`! | **Enforced in `run_cprr_phases_ch.py`** |
| **3. Target-Aware Feature Leakage** | Standardizing or engineering candidate features using global stats, target coordinates, `site_id`, or `chainage_m`. | `ALL_CANDIDATE_FEATURES` (`45` cols) explicitly omits `site_id`, `chainage_m`, `latitude`, `longitude`, `cand_label`, `cand_site_dist_m`. Train scalers & `fit_speed_nuisance_model` fit strictly inside `outer_train` / `inner_fold 3-k`. | **Asserted by Schema Unit Test** |
| **4. Test Label Peeking in Feature Extraction / Selection** | `label_candidates_strict_train_only` touching `sites` on test or validation splits incorrectly. | Test candidate generation passes `label_sids = None`, omitting `cand_label` / target distance columns from cached test candidate tables completely. | **Verified in `build_and_cache_candidate_pools`** |
| **5. Operational Budget & Spacing Cheating** | Relaxing `min_spacing_m < 20 m` or increasing `budget > 3`. | All primary & CPRR ranker comparisons use `budget = 3`, `min_spacing_m = 20.0`, `tolerance_m = 5.0` inside common `EventScorer`. | **Verified across Phases A–K** |

---

## 2. Inner Partition Bitwise Complement Property

Inside each outer `train` fold (`5` physical training sites, `13` runs):
- `inner_fold = 0`: `(held_runs = group 0, held_sites = group 0)`
- `inner_fold = 1`: `(held_runs = group 0, held_sites = group 1)`
- `inner_fold = 2`: `(held_runs = group 1, held_sites = group 0)`
- `inner_fold = 3`: `(held_runs = group 1, held_sites = group 1)`

Pairs `(0, 3)` and `(1, 2)` satisfy **`runs(k) ∩ runs(3-k) = ∅`** and **`sites(k) ∩ sites(3-k) = ∅`**, yielding **`585` genuine multi-site development opportunities** free of both detector-level and ranker-level leakage.
