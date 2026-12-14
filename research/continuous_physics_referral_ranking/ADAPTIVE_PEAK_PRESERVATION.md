# Adaptive Peak-Preserving Spatial Scales (`Phase E` — Development Audit)

Source evidence: [`evidence/phase_e_adaptive_spatial_dev.csv`](evidence/phase_e_adaptive_spatial_dev.csv), [`evidence/phase_c_extraction_dev.csv`](evidence/phase_c_extraction_dev.csv)

## 1. Fixed Spatial Smoothing Trade-Off vs Morphology-Gated Scale Blending

Evaluating single-radius continuous box kernels across `r ∈ {0, 3, 5, 10, 15} m` on identical `box10_local_max` candidate coordinates reveals why fixed smoothing alone cannot be optimal for all physical sites:

| Method | Extractor | Val K=1 (`MAE m`) | Val K=3 Exact | OOF K=3 (`585`) | OOF K=3 MAE (m) | OOF MRR | OOF Slow / Fast | Key Site Behavior |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `scale_r0_raw` | `box10_local_max` | 20/27 (`1.262`) | **25** | 216/585 | 2.152 | 0.8421 | 0.389 / 0.366 | Sharp precision, noisy variance |
| `scale_r3_narrow` | `box10_local_max` | 19/27 (`1.029`) | 24 | 238/585 | 2.197 | 0.8927 | 0.456 / 0.398 | Site 4 peaks (`39/39`), noisy elsewhere |
| `scale_r5_interm` | `box10_local_max` | 18/27 (`1.928`) | 24 | 257/585 | 2.276 | 0.9045 | 0.489 / 0.430 | Site 8 peaks (`55/78`) |
| `scale_r10_ref50` | `box10_local_max` | **21/27** (`1.432`) | 23 | 276/585 | 2.010 | 0.9444 | **0.522** / 0.463 | Balanced baseline |
| `scale_r15_broad` | `box10_local_max` | **21/27** (`1.472`) | 21 | 254/585 | 2.316 | 0.9231 | 0.489 / 0.424 | Helps Site 2 (`25/78`) & Site 6 (`22/39`), blurs Site 4 (`28/39`) |
| `multiscale_max_5_10` | `box10_local_max` | 18/27 (`1.928`) | 24 | 266/585 | 2.245 | 0.9103 | 0.511 / 0.444 | Naive `max()` promotes noisy `r=5` background spikes |
| **`morph_adaptive_box5_10`** | **`box10_local_max`** | **21/27 (`1.321`)** | 22 | **280/585 (+4)** | **1.998** | **0.9487** | **0.522 / 0.471** | Gains on Sites 3, 5 (`+2`), 6, 8, 9 simultaneously |
| `multiscale_union_det10` | `multiscale_union` | 21/27 (`1.432`) | 23 | 276/585 | 2.010 | 0.9444 | 0.522 / 0.463 | Adding extra `box5` peaks adds no gain under `det10` |

## 2. Sub-Grid Centroid Refinement (`Phase C1` — Zero-Parameter Localization Fix)

Refining each local maximum coordinate inside a bounded `±2.5 m` window using continuous support-weighted centroids (`box10_local_max_c25`) improves exact alignment without touching ground-truth labels:
- **`val_k3_exact`: `23/27 -> 27/27 (+4)`!** Every single outer validation site-opportunity moves cleanly inside exact constrained matching tolerance.
- **`oof_k3_greedy`: `276 -> 277/585 (+1)`** and **`oof_k5_greedy`: `393 -> 398/585 (+5)`** (`phase_c_extraction_dev.csv`).

## 3. Mechanism of `morph_adaptive_box5_10`

Instead of taking a brittle uncalibrated `max(box5, box10)` (`266/585`, `-10`), `morph_adaptive_box5_10` learns only the `75th` percentile threshold $\tau$ of `morph_narrow_to_broad = (s3 + 0.02)/(s10 + 0.02)` on `train_cand == 1` instances, and applies a bounded sigmoid gate $w_5 \in [0, 0.5]$ to blend `(1 - w_5)*det_soft_box10 + w_5*det_soft_box5`.

- On narrow impulsive peaks ($s_3 \gg s_{10}$), `box5` weight rises toward `0.5`, rescuing smoothed-down narrow events (`Site 5: 50 -> 52/78`, `Site 8: 50 -> 51/78`, `Site 3: 50 -> 51/78`).
- On broad background plateaus, $w_5 \to 0$, retaining the full variance-reduction benefit of `box10`.
- **Both localization error (`val K=1 MAE 1.432 -> 1.321 m`, `oof K=3 MAE 2.010 -> 1.998 m`) AND OOF MRR (`0.9444 -> 0.9487`) improve simultaneously.**
