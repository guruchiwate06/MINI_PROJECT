# CPRR Systematic Ablation Results (`Phase J` Dev Ladder vs `Phase K` Held-Out Contrast)

Sources: [`evidence/phase_j_dev_ladder.csv`](evidence/phase_j_dev_ladder.csv) and [`evidence/frozen_cprr_replay.csv`](evidence/frozen_cprr_replay.csv)

## 1. Complete `16`-Configuration Development Ladder (`585` Disjoint OOF Opps & `27` Outer-Val Opps)

| Config ID | Extractor | Uses TCN | Val K=1 (`MAE m`) | Val K=3 Greedy / Exact | OOF K=3 Greedy / Exact (`585`) | OOF MAE (m) | OOF K=5 | OOF Slow / Fast | OOF AtoB / BtoA | Dev Selection Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CPRR-0_ref50` | `box10_local_max` | 0 | 21/27 (`1.432`) | 27 / 23 | 276 / 276 | 2.010 | 393 | 0.522 / 0.463 | 0.502 / 0.453 | Baseline |
| `CPRR-1_c25` | `box10_c25` | 0 | 21/27 (`1.162`) | **27 / 27** | 277 / 277 (+1) | **1.905** | **398** | 0.522 / 0.465 | 0.507 / 0.453 | Component check |
| `CPRR-2_adaptive` | `box10_local_max` | 0 | 21/27 (`1.321`) | 27 / 22 | 280 / 280 (+4) | 1.998 | 389 | 0.522 / 0.471 | 0.511 / 0.458 | Component check |
| `CPRR-2b_c25_adaptive` | `box10_c25` | 0 | 21/27 (`1.295`) | 27 / 25 | 281 / 281 (+5) | 1.915 | **398** | 0.511 / 0.475 | 0.502 / **0.467** | Strong dev runner-up |
| `CPRR-3a_res15_hgb_phys42` | `box10_local_max` | 0 | 21/27 (`1.543`) | 27 / 21 | 280 / 280 (+4) | 2.012 | 391 | 0.500 / 0.475 | 0.502 / 0.464 | `alpha=0.15` sweep |
| `CPRR-3b_res25_hgb_phys42` | `box10_local_max` | 0 | 21/27 (`1.859`) | 27 / 21 | 281 / 281 (+5) | 2.005 | 387 | 0.500 / 0.477 | 0.507 / 0.464 | `alpha=0.25` sweep |
| `CPRR-3c_res35_hgb_phys42` | `box10_local_max` | 0 | 21/27 (`1.785`) | 27 / 22 | 272 / 272 (-4) | 1.939 | 382 | 0.489 / 0.461 | 0.498 / 0.444 | Over-weight collapses |
| `CPRR-3d_res25_hgb_drop_ch2` | `box10_local_max` | 0 | 21/27 (`1.802`) | 27 / 22 | 281 / 281 (+5) | 2.009 | 387 | 0.500 / 0.477 | 0.507 / 0.464 | Dropping ch2 neutral |
| `CPRR-3e_res25_hgb_stream39` | `box10_local_max` | 0 | 21/27 (`1.729`) | 27 / 22 | 281 / 281 (+5) | 1.996 | 383 | 0.511 / 0.475 | 0.511 / 0.461 | Causal stream holds `+5` |
| **`CPRR-3f_res25_hgb_morph_det`** | `box10_local_max` | 0 | **21/27 (`1.359`)** | **27 / 23** | **283 / 281 (+7)** | 2.026 | 390 | **0.500 / 0.481** | **0.516 / 0.464** | **LOCKED DEV WINNER** |
| `CPRR-4a_adaptive_res15_hgb` | `box10_local_max` | 0 | 21/27 (`1.432`) | 27 / 21 | 282 / 282 (+6) | 2.044 | 391 | 0.500 / 0.479 | 0.502 / **0.469** | Combined runner-up |
| `CPRR-4b_adaptive_res25_hgb` | `box10_local_max` | 0 | 21/27 (`1.674`) | 27 / 22 | 278 / 278 (+2) | 2.028 | 383 | 0.489 / 0.473 | 0.502 / 0.458 | Slight double-boost |
| `CPRR-4c_c25_adaptive_res25_hgb` | `box10_c25` | 0 | 21/27 (`1.358`) | 27 / 24 | 281 / 281 (+5) | 1.952 | 379 | 0.500 / 0.477 | 0.498 / **0.469** | Combined `c25+morph+hgb` |
| `CPRR-4d_c25_adaptive_res15_hgb` | `box10_c25` | 0 | 21/27 (`1.490`) | 26 / 25 | 279 / 279 (+3) | 1.916 | 386 | 0.500 / 0.473 | 0.493 / 0.467 | Slight `K=3` val dip |
| `CPRR-5_c25_adaptive_res25_hgb_tcn` | `box10_c25` | **1** | 21/27 (`1.358`) | 27 / 24 | **278 / 278 (-3 vs 4c)** | 1.953 | 377 | 0.500 / 0.471 | 0.498 / 0.461 | Ineligible (`+TCN` hurts!) |
| `CPRR-6_c25_adaptive_res25_logreg` | `box10_c25` | 0 | 21/27 (`1.295`) | 27 / 25 | 270 / 270 (-6 vs ref50) | **1.887** | 379 | 0.489 / 0.457 | 0.498 / 0.439 | Linear HGB check |

## 2. Key Ablation Insights

1. **Residual Weight Window (`alpha` Sweep):** `alpha=0.15` (`280/585`) -> `alpha=0.25` (`281/585`) -> `alpha=0.35` (`272/585`). Too much learned weight overpowers calibrated window probabilities and drops `-9` OOF hits.
2. **Pruning Uncalibrated Channel Noise Helps DEV Generalization:** Restricting HGB strictly to `MORPHOLOGY + NON-TCN DETECTOR` features (`21` features vs `42` or `46`) lifted OOF from `281 -> 283/585` (`+7` above `ref50`), raising both fast-speed (`0.4626 -> 0.4808`) and directional rates while halving tree feature-scanning cost.
3. **Why DEV (`283/585`) Failed to Translate Into Primary Held-Out Gain (`47/81` vs `50/81`):** Comparing `phase_j_dev_ladder.csv` against `frozen_cprr_replay.csv` reveals the exact generalization gap: `outer_train` has only 6 training sites per fold (`n=6`), so learned tree thresholds over-adjust borderline score distributions around Site 1/2/9 boundary cases (`Site 9: 8/9 -> 7/9` for `3f`, `8/9 -> 3/9` for `4c`) when transferred onto an unseen fold's 3 held-out sites.
4. **Centroid Refinement (`c25`) Is the Most Reliable Zero-Overfit Improvement:** With **zero learned parameters**, `CPRR-1_c25` improved `val K=3 exact` (`23 -> 27/27`), `OOF K=3` (`276 -> 277/585`), `test K=1 MAE` (`2.513 -> 2.303 m`), `test K=3 MAE` (`2.575 -> 2.451 m`), and `test K=5` (`63 -> 65/81`) with zero negative site regressions!
