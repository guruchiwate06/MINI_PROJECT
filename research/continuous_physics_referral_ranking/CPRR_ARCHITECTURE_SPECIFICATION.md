# CPRR Architecture Specification (`Continuous Physics-Aware Referral Ranking`)

**Architecture Working Name:** `CPRR — Continuous Physics-Aware Referral Ranking` (Provisional)

## 1. Design Philosophy: Why Candidate-Level Residual Physics Ranking

Rather than replacing calibrated `18`-feature Soft-Ambiguity RF window probabilities (`det_soft_box10`) with heavier neural sequence models or standalone linear rankers, CPRR treats window classification and physical inspection referral as **strictly coupled but distinct decision stages**:

1. **Continuous Observed-Support Field ($\hat{p}(x)$):** Eliminates arbitrary 5 m origin aliasing (`±14 pp` grid-origin swings eliminated to `0` swing on candidate detection).
2. **Adaptive Scale Preservation & Centroid Localization:** Preserves sharp defect peaks (`box5` blending for narrow morphology) and refines discrete rounding offsets (`±2.5 m` bounded support-aware centroiding).
3. **Structured Candidate Representation ($\mathbf{z}_c \in \mathbb{R}^{42}$):** Describes complete physical peak morphology, robust physics contrast/entropy drop, neighbor competition geometry, and speed/support reliability—**with zero TCN interference and zero target/spatial coordinate shortcuts**.
4. **Calibrated Residual Learning ($\alpha \le 0.25$):** Combines the dense `~30,000+` window statistical prior with sparse `~375`-positive candidate physics via bounded convex residual fusion, rescuing rank-4/5 borderline events without uncalibrating broad plateaus.

## 2. Implemented Modular Software Stack (`model_training/cprr/`)

| Module | Public Functions & Classes | Responsibility |
|---|---|---|
| [`model_training/cprr/core.py`](../../model_training/cprr/core.py) | `fit_rf18_softambig`, `build_continuous_map`, `compute_multiscale_maps`, `extract_continuous_peaks`, `select_referrals`, `evaluate_referrals` | Reproduces `CPRR_REFERENCE_50` exact `ROBUST18_COLS_ORDERED` window scoring, 0.5 m gap-isolated multi-kernel spatial maps, plateau/prominence/centroid peaks, and greedy/exact `> 20 m` budget-`K` selection. |
| [`model_training/cprr/candidates.py`](../../model_training/cprr/candidates.py) | `DETECTOR_FEATURES`, `MORPHOLOGY_FEATURES`, `PHYSICS_FEATURES`, `CONTEXT_FEATURES`, `RELIABILITY_FEATURES`, `PHYSICS_ONLY_CANDIDATE_FEATURES`, `STREAMING_SAFE_FEATURES`, `fit_speed_nuisance_model`, `extract_candidate_features`, `label_candidates_strict_train_only` | Extracts target-free `46`-column candidate descriptors (`42` physics-only without TCN; `39` causal streaming-safe), fits linear speed-MAD nuisance slopes strictly on training negatives, and attaches train-only candidate supervision (`1` `<=5 m`, `-1` `5–18 m`, `0` `>18 m`). |
| [`model_training/cprr/ranking.py`](../../model_training/cprr/ranking.py) | `PairwiseLogisticRanker`, `ListwiseLinearRanker`, `ClassifierCandidateRanker`, `residual_blend_score`, `evaluate_candidate_referrals`, `compute_candidate_ranking_metrics` | Implements site-balanced pairwise PyTorch logistic ranker, listwise Softmax-KL traversal ranker, regularized Logistic Regression / shallow HistGradientBoosting candidate scorers, bounded residual blending, and component-scaffold `EventScorer` evaluation. |
| [`model_training/rail_care/test_cprr.py`](../../model_training/rail_care/test_cprr.py) | `CprrInvariantTests` | Enforces zero-leakage feature exclusions, unsupported gap isolation across all kernels, continuous peak containment `[support_min_m, support_max_m]`, strict `>20 m` NMS spacing, and synthetic rank-4 peak rescue tests. |

## 3. Data Flow Diagram

Raw 6-channel acceleration (`channel1..6_{iqr,mad,entropy}` + `raw_rms_mean`, `raw_kurt_max`)
→ `fit_rf18_softambig` (outer-train only, `6–18 m` buffer weight `0.5`)
→ `build_continuous_map` across `box3 / box5 / box10 / box15 / raw` on strict connected components (`step = 0.5 m`)
→ `extract_continuous_peaks` (`box10` local maxima `min_peak_dist >= 3.0 m`, optional `±2.5 m` centroid refinement bounded inside `[support_min_m, support_max_m]`)
→ `extract_candidate_features` (`42` physics-only descriptors; train-fitted `speed_reg_params`)
→ `adaptive_scale_gate` (`morph_narrow_to_broad` threshold $\tau = Q_{0.75}$ fitted on `train_cand == 1`)
→ `ClassifierCandidateRanker(kind="hgb", max_depth=3, min_samples_leaf=12, max_iter=60)` + `residual_blend_score(base, rank_score, alpha)`
→ `select_referrals(budget=K, min_spacing_m=20.0)`
→ **One-to-One Physical Event Matching (`EventScorer`, inclusive tolerance `5.0 m`)**

## 4. Non-Negotiable Architectural Safeguards

1. **Disjoint Cross-Fitting (`3 - k` Complement):** Candidate rankers evaluated on `inner_fold = k` are fitted exclusively on `inner_fold = 3 - k` (`0 <-> 3`, `1 <-> 2`), guaranteeing ZERO overlapping traversals and ZERO overlapping physical sites between training and OOF candidate evaluation.
2. **Component Gap Integrity:** Continuous grids never interpolate across disconnected support intervals; `build_continuous_map` segments every run via `support_components` before grid construction.
3. **Target-Free Inference:** Neither candidate extraction, centroid refinement, scaling gate, nor trained scorer accesses ground-truth coordinates, site IDs, GPS lat/lon, or chainage lookup features at inference time.
