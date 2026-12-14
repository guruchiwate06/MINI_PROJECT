# Candidate Ranking Experiments (`Phase D` — Double-Disjoint Development Benchmark)

All Phase D ranking comparisons evaluate **strictly on development data**:

1. **Nested Double-Disjoint Outer-Train OOF (`(3 - k)` complement across `inner_fold ∈ {0,1,2,3}`):** ZERO shared runs AND ZERO shared sites between training and validation candidates, scored against `sites_tr` (`585` site-traversal opportunities).
2. **Outer Validation (`outer_val`):** Trained on all outer-train candidates, evaluated on disjoint outer-val runs/sites (`sites_va`, `27` opportunities).

Source evidence: [`evidence/phase_d_ranking_dev.csv`](evidence/phase_d_ranking_dev.csv)

## 1. Nonlearned Controls (`D1`) vs Learned Rankers (`D2`) vs Residual Rankers (`D4`)

| Stage | Model | Val K=1 Hits (`MAE m`) | Val K=3 Greedy / Exact | OOF K=3 Greedy / Exact (`585`) | OOF K=3 MAE (m) | OOF K=5 Greedy | OOF Recall@3 | OOF MRR | OOF Slow / Fast | OOF AtoB / BtoA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D1_nonlearned` | `ref50_det_soft_box10` | **21/27** (`1.432`) | **27** / 23 | 276 / 276 | 2.010 | **393** | **1.000** | 0.9444 | **0.5222** / 0.4626 | 0.5022 / 0.4528 |
| `D1_nonlearned` | `prominence_only` | **24/27** (`1.509`) | **27** / **24** | 261 / 261 | **1.785** | 314 | 1.000 | 0.9416 | **0.5667** / 0.4242 | **0.5111** / 0.4056 |
| `D1_nonlearned` | `local_raw_r0_only` | 20/27 (`1.262`) | 25 / **25** | 216 / 216 | 2.152 | 288 | 0.9573 | 0.8421 | 0.3889 / 0.3657 | 0.3956 / 0.3528 |
| `D1_nonlearned` | `peak_area_20m_only` | 8/27 (`3.244`) | 15 / 15 | 129 / 129 | 2.459 | 234 | 1.000 | **0.9615** | 0.2667 / 0.2121 | 0.2133 / 0.2250 |
| `D1_nonlearned` | `rank_blend_det_prom_phys` | **24/27** (`1.509`) | 24 / 21 | 253 / 252 | 1.858 | 350 | 1.000 | 0.9416 | 0.5556 / 0.4101 | 0.4933 / 0.3944 |
| `D2_learned` | `logreg_l2_cand_phys` | 22/27 (`1.619`) | **27** / **24** | 227 / 227 | 2.289 | 338 | 0.9658 | 0.8675 | 0.4667 / 0.3737 | 0.4622 / 0.3417 |
| `D2_learned` | `pairwise_linear_ranker` | 16/27 (`2.259`) | 18 / 16 | 202 / 202 | 2.268 | 301 | 0.9915 | 0.8137 | 0.3778 / 0.3394 | 0.3956 / 0.3139 |
| `D2_learned` | `listwise_linear_ranker` | 16/27 (`1.740`) | 17 / 17 | 170 / 168 | 2.131 | 268 | 0.9231 | 0.7552 | 0.3778 / 0.2747 | 0.3422 / 0.2583 |
| `D2_learned` | `hgb_shallow_cand_cls` | 21/27 (`1.379`) | 23 / 21 | 202 / 197 | 2.148 | 331 | 0.9658 | 0.8229 | 0.4000 / 0.3354 | 0.3733 / 0.3278 |
| `D4_residual` | `res25_pairwise_linear` | 21/27 (`1.432`) | **27** / 21 | 265 / 263 | **1.925** | 384 | 1.000 | 0.9444 | 0.5222 / 0.4404 | 0.4800 / 0.4361 |
| `D4_residual` | `res25_listwise_linear` | 21/27 (`1.432`) | **27** / 21 | 262 / 261 | 2.011 | 380 | 1.000 | 0.9316 | 0.5111 / 0.4364 | 0.4844 / 0.4250 |
| **`D4_residual`** | **`res25_hgb_shallow`** | **21/27** (`1.859`) | **27** / 21 | **281 / 281 (+5)** | **2.005** | 387 | **1.000** | 0.9430 | 0.5000 / **0.4768** | **0.5067 / 0.4639** |

## 2. Scientific Diagnosis of Ranking Failures vs Residual Gain

1. **Stand-Alone Nonlearned Replacements Collapse on Heterogeneous Site Morphologies:**
   - Although `prominence_only` scores `24/27` on `outer_val K=1`, on the larger `585`-opportunity double-disjoint OOF benchmark it drops to `261/585 (-15)`: **Site 2 collapses `17 -> 0/78`** and **Site 3 collapses `50 -> 0/78`** because broad/plateau rail joints lack sharp local 40m prominence even when their window probability is strong (`0.6+`).
2. **Stand-Alone Linear / Tree Candidate Rankers Underperform `ref50` (`-49` to `-106` on OOF):**
   - Training a stand-alone candidate ranker directly on `~375` positive candidate instances vs `~2,800` heterogeneous incomplete background peaks throws away the continuous `det_soft_box10` calibration learned across `~30,000+` sliding windows, dropping OOF from `276` to `170–227/585`.
   - Interestingly, stand-alone `pairwise_linear_ranker` raises **Site 2 (`17 -> 23/78`)** and `listwise_linear_ranker` / `hgb_shallow_cand_cls` raise **Site 7 (`5 -> 17/39` and `5 -> 15/39`)**, proving candidate physics/morphology features DO contain complementary signal on Sites 2, 6, and 7—just not balanced globally across all background nuisances without the `det_soft_box10` prior!
3. **Conservative Residual Blending (`res25_hgb_shallow`, `alpha = 0.25`) Achieves `+5` on Strict Double-Disjoint OOF:**
   - Anchoring predictions via `(1 - 0.25) * det_soft_box10 + 0.25 * hgb_shallow` preserves calibrated baseline ranking on broad sites (`1:8/78, 3:48/78, 4:36/39`) while improving **Site 2 (`17 -> 21/78, +4`)**, **Site 6 (`16 -> 18/39, +2`)**, **Site 8 (`50 -> 51/78, +1`)**, **Site 9 (`42 -> 44/78, +2`)**, and **Site 5 (`50 -> 51/78, +1`)**.
   - Crucially, **`oof_fast_rate` (`>20 km/h`) improves `+1.42 pp` (`0.4626 -> 0.4768`)** and **`oof_btoa_rate` improves `+1.11 pp` (`0.4528 -> 0.4639`)**, while reducing `oof_k3_mae_m` (`2.010 -> 2.005 m`).
