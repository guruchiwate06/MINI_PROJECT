# CPRR Candidate Feature Dictionary (Phase C2)

Every candidate `c` extracted from a traversal's continuous spatial score map carries **`45` zero-leakage structural features** across five physical/morphological families ([candidates.py](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_cprr/model_training/cprr/candidates.py)).

> [!IMPORTANT]
> **Forbidden Features (Excluded by Construction):** Absolute GNSS coordinates (`latitude`, `longitude`), site identifiers (`site_id`, `cand_nearest_site`), target proximity (`cand_site_dist_m`), held-out labels, or absolute corridor `chainage_m` are **never** permitted in model inputs.

---

## 1. Feature Inventory (`ALL_CANDIDATE_FEATURES = 45`, `PHYSICS_ONLY = 41`, `STREAMING_SAFE = 38`)

| Family (`Count`) | Feature Name | Computation & Physical Semantics | Streaming Safe? |
| --- | --- | --- | --- |
| **Detector Evidence (`12`)** | `det_soft_box10`, `det_soft_box5`, `det_soft_box3`, `det_soft_box15` | Continuous unquantized `local_scores` (`rw=0.5`) averaged with boxcar radii `{3, 5, 10, 15} m` at peak coordinate. | Yes |
| | `det_soft_raw_r0` | Nearest un-smoothed window `_local_scores` (`r=0`). | Yes |
| | `det_rf18_box10` | Hard-binary `rf18` (`cont_box10`) score comparator at peak. | Yes |
| | `det_tcn_box10`, `det_tcn_box3` | Repaired residual `TCN narrow_e8` (`cont_box10` / `cont_box3`) score (`omitted in PHYSICS_ONLY`). | Yes |
| | `det_rf_tcn_diff`, `det_rf_tcn_min` | Detector disagreement (`soft_box10 - tcn_box10`) & conservative agreement (`min`) (`omitted in PHYSICS_ONLY`). | Yes |
| | `det_corridor_rank_pct`, `det_score_z_run` | Candidate percentile rank & robust median/IQR z-score across the full traversal. | **No** (Full traversal) |
| **Peak Morphology (`11`)** | `morph_prominence_40m` | Topographic drop relative to higher of left/right col minima within `±40 m` (same support component). | Yes |
| | `morph_width_half_max_m`, `morph_plateau_len_m` | Continuous width `>= half_height` (`±40 m`) & plateau span `>= 98%` peak height (`±10 m`). | Yes |
| | `morph_area_20m` | Integrated excess score above local median inside `±10 m`. | Yes |
| | `morph_left_slope`, `morph_right_slope`, `morph_curvature`, `morph_asymmetry` | `±2.0 m` finite-difference slopes, second-difference curvature, and directional skew ratio. | Yes |
| | `morph_multiscale_std` | Standard deviation across `{r=0, 3, 5, 10, 15} m` scores (scale sensitivity). | Yes |
| | **`morph_narrow_to_broad`** | `(box3 + 0.02) / (box10 + 0.02)` — detects sharp spikes suppressed by `10 m` averaging (`Site 4/6`). | Yes |
| | `morph_prominence_to_height` | Relative prominence ratio `prominence / (score + 1e-4)`. | Yes |
| **Physics Evidence (`12`)** | `phys_iqr_no_ch2_mean`, `phys_mad_mean`, `phys_entropy_mean` | Mean robust spread (`Ch 1,3,4,5,6` IQR & all-6 MAD) and spectral entropy inside `±5 m`. | Yes |
| | `phys_ch1_mad`, `phys_ch3_mad`, `phys_ch1_entropy` | Dominant high-SNR bogie/body channel signatures identified in Deep Diagnosis `D1–D2`. | Yes |
| | `phys_ch2_iqr` | Explicit `Channel 2` IQR tracker (tested in Phase F nuisance ablation due to `-0.814` speed correlation). | Yes |
| | `phys_mad_contrast_ratio`, `phys_rms_ratio` | Local `±5 m` MAD / max RMS divided by `[15, 45] m` flanking annulus median (`self-calibrated`). | Yes |
| | `phys_entropy_drop`, `phys_kurt_max`, `phys_ch_agreement` | Spectral entropy drop below annulus median; local peak kurtosis; fraction of `6` channels exceeding `med + 1.5*MAD`. | Yes |
| **Contextual Evidence (`6`)** | `ctx_dist_nearest_cand_m`, `ctx_dist_stronger_cand_m` | Corridor distance (`m`) to nearest peak & nearest higher-scoring peak (`predicts >20 m NMS interference`). | Yes |
| | `ctx_stronger_within_25m`, `ctx_n_peaks_within_35m` | Indicator of higher-scoring peak inside `(0, 25] m` & local candidate density (`±35 m`). | Yes |
| | `ctx_rival_ratio_40m` | Strength of highest competing peak in `[5, 40] m` normalized by own height. | Yes |
| | **`ctx_perturb_retention_2_5m`** | `min(score(x-2.5), score(x+2.5)) / (score(x) + 1e-4)` — plateau stability under `±2.5 m` GNSS jitter! | Yes |
| **Reliability (`5`)** | `rel_support_completeness_20m`, `rel_near_boundary` | Observed contiguous support coverage across `[x-10, x+10]` and support-edge indicator (`< 12 m`). | Yes |
| | `rel_speed_kmh`, **`rel_mad_speed_residual`** | Run speed (`km/h`) & local MAD residual relative to linear negative-window speed fit (`train-only`). | Yes |
| | `rel_mad_within_run_z` | Within-run median/IQR standardized MAD (`declared full-traversal normalization`). | **No** (Full traversal) |
