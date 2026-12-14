# Physics Nuisance Rejection Controls (`Phase F` — Development Sensitivity)

Source evidence: [`evidence/phase_f_nuisance_rejection_dev.csv`](evidence/phase_f_nuisance_rejection_dev.csv)

## 1. Controlled Feature-Family Ablations (Pure Ranker vs Residual Blend)

Starting from `PHYSICS_ONLY_CANDIDATE_FEATURES` (`42` columns in feature tensor: 8 non-TCN detector + 11 morphology + 12 physics + 6 context + 5 reliability), Phase F tests bounded subtractions targeting hypothesized nuisance modes (**ch2 high-speed susceptibility, speed-MAD scaling drift, full-run acausal statistics, and raw-channel absence**) strictly on DEV:

| Feature Subset | # Cols | Scoring Mode | Val K=1 (`MAE m`) | Val K=3 Exact | OOF K=3 (`585`) | OOF MAE (m) | OOF Slow / Fast |
|---|---:|---|---:|---:|---:|---:|---:|
| `physics_all_41` | 42 | `pure_ranker` (`pairwise`) | 16/27 (`2.259`) | 16 | 202/585 | 2.268 | 0.3778 / 0.3394 |
| `drop_ch2_iqr_40` | 41 | `pure_ranker` (`pairwise`) | **20/27** (`2.114`) | **23** | **203/585 (+1)** | **2.263** | 0.3889 / 0.3394 |
| `speed_residual_invariant_37` | 38 | `pure_ranker` (`pairwise`) | **20/27** (`2.114`) | **23** | **204/585 (+2)** | 2.281 | 0.3889 / **0.3414** |
| `streaming_safe_38` | 39 | `pure_ranker` (`pairwise`) | 17/27 (`2.175`) | 18 | 200/585 | 2.275 | 0.3889 / 0.3333 |
| `morphology_plus_detector_only` | 19 | `pure_ranker` (`pairwise`) | **21/27** (`1.758`) | **26** | **211/585 (+9)** | **2.201** | 0.3889 / **0.3556** |
| `physics_all_41` | 42 | `res25_blend` (`alpha=0.25`) | **21/27** (`1.432`) | 21 | 265/585 | 1.925 | **0.5222** / 0.4404 |
| `drop_ch2_iqr_40` | 41 | `res25_blend` (`alpha=0.25`) | **21/27** (`1.601`) | **24** | 264/585 | 1.947 | **0.5222** / 0.4384 |
| `speed_residual_invariant_37` | 38 | `res25_blend` (`alpha=0.25`) | **21/27** (`1.601`) | 23 | 264/585 | 1.947 | **0.5222** / 0.4384 |
| `streaming_safe_38` | 39 | `res25_blend` (`alpha=0.25`) | **21/27** (`1.432`) | 22 | 262/585 | **1.897** | **0.5222** / 0.4343 |
| `morphology_plus_detector_only` | 19 | `res25_blend` (`alpha=0.25`) | **21/27** (`1.359`) | 22 | **268/585 (+3)** | 1.962 | 0.5000 / **0.4505** |

## 2. Diagnostic Conclusions

1. **Removing `ch2_iqr` & Uncalibrated Speed Features Stabilizes Outer-Val (`val_k1: 16 -> 20/27`, `val_k3_exact: 16 -> 23/27`) for Linear Rankers:**
   - Channel 2 IQR shifts across speeds/passes; dropping `phys_ch2_iqr` and absolute speed-amplitude features immediately eliminates linear ranker variance on the validation corridor (`+4` Val K=1, `+7` Val K=3 exact).
2. **However, Under Linear Residual Blending, Full `PHYSICS_ONLY` Features + HGB Remains Stronger (`281/585` vs `264–268/585`):**
   - Because nonlinear HistGradientBoosting (`hgb_shallow`) conditions splits on speed-context (`rel_speed_kmh`, `rel_mad_speed_residual`) rather than imposing global linear coefficients on shifted physics channels, `HGB` handles multi-speed heterogeneity more gracefully than linear pairwise models (`Phase J` verifies explicit HGB sensitivity across nuisance feature subsets).
3. **Strict Causality Check (`streaming_safe_38`):**
   - Removing acausal whole-traversal normalization (`det_corridor_rank_pct`, `det_score_z_run`, `rel_mad_within_run_z`) drops linear residual OOF by only `3` hits (`265 -> 262/585`) and slightly improves `OOF MAE` (`1.925 -> 1.897 m`). Full online streaming deployment is therefore feasible with minor degradation (~0.5 pp).
