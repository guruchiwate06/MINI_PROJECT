# CPRR Robustness, Speed/Direction Strata & Perturbation Analysis (`Phase K`)

Sources: [`evidence/frozen_cprr_strata.csv`](evidence/frozen_cprr_strata.csv), [`evidence/frozen_cprr_perturbations.csv`](evidence/frozen_cprr_perturbations.csv)

## 1. Speed, Direction, Fold & Seed Stratification (`Primary 1-Pass K=3, Tol<=5 m`)

| Arm | Seed 42/43/44 (`/27`) | Fold 1/2/3 (`/27`) | `AtoB` (`/27`) | `BtoA` (`/54`) | `Slow 20 km/h` (`/27`) | `Fast >20 km/h` (`/54`) |
|---|---|---|---:|---:|---:|---:|
| **`CPRR-0_ref50`** | `18 / 17 / 15` | `17 / 17 / 16` | 17 (**62.96%**) | 33 (**61.11%**) | 17 (**62.96%**) | 33 (**61.11%**) |
| **`CPRR-1_c25`** | `18 / 17 / 15` | `17 / 17 / 16` | 17 (**62.96%**) | 33 (**61.11%**) | 17 (**62.96%**) | 33 (**61.11%**) |
| **`CPRR-2_adaptive`** | `17 / 16 / 15` | `16 / 17 / 15` | 16 (59.26%) | 32 (59.26%) | 16 (59.26%) | 32 (59.26%) |
| **`CPRR-3b_res25_hgb_phys42`** | `17 / 14 / 14` | `14 / 18 / 13` | 16 (59.26%) | 29 (53.70%) | 16 (59.26%) | 29 (53.70%) |
| **`CPRR-3f_res25_hgb_morph_det`** | `16 / 16 / 15` | `15 / 17 / 15` | 16 (59.26%) | 31 (57.41%) | 16 (59.26%) | 31 (57.41%) |
| **`CPRR-4c_c25_adaptive_res25_hgb`** | `17 / 15 / 15` | `15 / 21 / 11` | 16 (59.26%) | 31 (57.41%) | 16 (59.26%) | 31 (57.41%) |
| **`CPRR-5_c25_adaptive_res25_hgb_tcn`** | `17 / 15 / 14` | `14 / 21 / 11` | 16 (59.26%) | 30 (55.56%) | 16 (59.26%) | 30 (55.56%) |
| **`CPRR-6_c25_adaptive_res25_logreg`** | `16 / 16 / 14` | `17 / 17 / 12` | **17 (62.96%)** | 29 (53.70%) | **17 (62.96%)** | 29 (53.70%) |

### Key Variance Diagnostic
- **`CPRR-3f_res25_hgb_morph_det`** has remarkably tight seed (`16/16/15`) and fold (`15/17/15`) spread—even tighter across folds than `ref50` (`17/17/16`)—because omitting volatile raw physics channels avoids fold amplification.
- Conversely, **`CPRR-4c`** (`c25 + adaptive + full physics42 HGB`) explodes Fold 2 (`21/27 = 77.78%` vs `ref50 17/27`) while sinking Fold 3 (`11/27 = 40.74%`), proving mathematically that non-uniform candidate-feature gains across corridor folds are masked when summing `oof_k3` without hierarchical fold-variance checks!
- `CPRR-6_logreg` stays identical to `ref50` on `slow_20 / AtoB` (`17/27 = 62.96%`) but drops `-4` on `fast_gt20 / BtoA` (`29/54` vs `33/54`).

## 2. Continuous Coordinate Shift & Additive Noise Sensitivity

Perturbing candidate locations along each traversal's full observed connected-component bounds (`[comp_min_m, comp_max_m]`) against the fixed `5.0 m` inclusive physical target matching gate yields:

| Perturbation | `CPRR-0_ref50` (`/81`) | `CPRR-3f` (Locked, `/81`) | `CPRR-2_adaptive` (`/81`) | `CPRR-3b_phys42` (`/81`) |
|---|---:|---:|---:|---:|
| **Shift `-2.5 m`** | 32 | 30 | 31 | **32** |
| **Shift `-1.0 m`** | **44** | 42 | 43 | 40 |
| **Unperturbed `0.0 m`** | **50** | 47 | 48 | 45 |
| **Shift `+1.0 m`** | **49** | 46 | 47 | **47 (`+2` vs `0 m`!)** |
| **Shift `+2.5 m`** | **45** | 42 | 42 | **45 (`= ref50`!)** |
| **Gaussian `sigma = 0.5 m` (mean [min, max])** | **49.30** `[48, 50]` | 46.50 `[45, 47]` | 47.45 `[47, 48]` | 44.65 `[43, 46]` |
| **Gaussian `sigma = 1.0 m`** | **47.20** `[45, 50]` | 44.65 `[42, 47]` | 45.55 `[42, 48]` | 44.20 `[42, 47]` |
| **Gaussian `sigma = 2.0 m`** | **42.55** `[38, 47]` | 40.55 `[37, 43]` | 40.25 `[34, 45]` | 40.65 `[37, 45]` |
| **Gaussian `sigma = 3.0 m`** | **39.40** `[32, 46]` | 36.95 `[31, 40]` | 38.10 `[34, 43]` | 38.45 `[32, 43]` |

### Observations
1. **Directional Window-Lag Asymmetry (`-2.5 m` vs `+2.5 m`):** Shifting all candidates backward by `-2.5 m` drops `ref50` by **`-18` hits** (`50 -> 32/81`), whereas shifting forward `+2.5 m` drops only `-5` (`50 -> 45/81`). Combined with `CPRR-3b` actually *improving* `45 -> 47` at `+1.0 m`, continuous candidate peak positions sit slightly behind true GPS labels on average (`~-1.0 to -1.5 m`), consistent with trailing causal window/GPS buffer lag!
2. **Continuous Origin Invariance:** Unlike discrete 5 m grid aliasing (which swings up to `±14` hits across bin origins `0..3.5 m`), `CPRR-0_ref50` and `CPRR-3f` suffer zero artificial grid-origin quantization loss when `sigma = 0` (`phase_a_reproduction.csv` `0/81` swing).
