# PCMC Baseline Comparison (`Phase K`)

## 1. Historical Ladder & Matched Held-Out Test Performance
All held-out test metrics below share the identical primary field endpoint (`1 traversal`, `K=3` referrals, `>20.0 m` strict spacing, `5.0 m` inclusive tolerance, common observed `5 m` support, `81` site-traversal opportunities across `3` folds × `3` seeds).

| Method / Family | Primary `1-Pass K=3 t=5m` (Greedy / Exact) | Own-Matched MAE (m) | Key Comparison Against Historical Baselines |
|---|---:|---:|---|
| Original TRACK-OT++ (historical) | 10 / 81 (exact 14/81) | — | Legacy baseline |
| Original V2 (historical) | 36 / 81 (exact 42/81) | — | Defective compact encoder |
| Historical local RF + TCN (historical) | 42 / 81 (exact 42/81) | — | Early TCN fusion |
| Repaired V2 RF+TCN (historical) | 44 / 81 (exact 44/81) | — | Temporal repair diluted 18-feat RF |
| 18-feature RF LTS `5 m` grid (historical) | 47 / 81 (exact 47/81) | — | Fixed `5 m @ 0 m` grid aliasing |
| Continuous logit fusion (historical) | 49 / 81 | — | Reduced grid shift sensitivity |
| `PCMC-0_ref50_c0` (`CPRR-0_ref50` reproduced) | 50 / 81 (`61.73%`, exact 50) | 2.5754 | Soft-ambiguity + continuous `box10` |
| `PCMC-0b_ref50_c25` (`CPRR-1_c25` reproduced) | 50 / 81 (`61.73%`, exact 50) | 2.4606 | Adds `±2.5 m` centroid refinement |
| CPRR-3f learned GBDT ranker (historical CPRR) | 47 / 81 (exact 47/81) | 2.4533 | High-DOF ranker overfit `4–5` train sites |
| **`PCMC-2_perm5_base` [FROZEN DEV WINNER]** | **53 / 81 (`65.43%`, exact 53)** | **2.4132** | **`+3` hits over `ref50`, `-0.162 m` MAE vs `ref50_c0`, zero column-order bias** |
| **`PCMC-1_ens9_base`** | **54 / 81 (`66.67%`, exact 54)** | **2.3459** | **`+4` hits over `ref50`, ZERO seed variance (`18/27` on every seed 42/43/44)** |
| **`PCMC-3_ens9_reg_b1`** | **54 / 81 (`66.67%`, exact 54)** | **2.1862** | **`ens9` + unlabeled `AtoB/BtoA` alignment tightens MAE by `-0.389 m` vs `ref50_c0`** |
| `PCMC-6_perm5_raw_coinc` | 52 / 81 (`64.20%`, exact 52) | 2.5013 | Direct clean-channel coincidence bonus |

*(Reporting note: `common_matched_mae_m` was left blank/`NaN` in `frozen_pcmc_replay.csv` because line 616 looked up `"PCMC-0_ref50"` instead of `"PCMC-0_ref50_c0"`; strict single-shot discipline forbids re-opening test runs to recompute that string-key join, so all comparisons report verified `own_matched_mae_m` explicitly.)*

---

## 2. Why Stabilized Ensembles Beat Both Single RF & Learned/Physics Re-Rankers
1. **`50 -> 53/81` (`PCMC-2_perm5_base`) and `50 -> 54/81` (`PCMC-1_ens9_base` / `PCMC-3_ens9_reg_b1`):**
   Eliminating `max_features="sqrt"` Monte Carlo subsampling lottery across correlated channels (`ROBUST18`) removes false clutter fluctuations that crowded out real `K=3` slots (`Sites 5, 6, 7`), gaining `+3` to `+4` primary hits while beating `ref50` across every seed and every site under LOSO!
2. **Why Persistence-Downweighted Rules (`PCMC-4/5/6b/7`) Stayed at `48–50/81` Despite Higher `Val_k1`:**
   Multiplying `p_peak` by `0.75 + 0.05 * P(c)` suppressed boundary **`Site 1` (`177 m`, fewer support scales)** and **`Site 2` (`3/9 -> 0/9`)**, offsetting big gains at interior **`Site 5` (`4/9 -> 8–9/9`)**. In contrast, un-attenuated peak scores (`PCMC-1`, `PCMC-2`, `PCMC-3`, `PCMC-6`) kept Sites 1 & 2 intact!
3. **Why Unlabeled Multi-Scale Union (`PCMC-6c_perm5_union_coinc`) Dropped (`30/81`):**
   Appending raw `box5` peaks onto `box10` flooded the `>20 m` NMS selector with un-smoothed clutter peaks; notice in `Phase D/K` oracle checks (`frozen_pcmc_oracle_bounds.csv`), **`box10` already captures `75–76/81` exact feasible oracle hits out of `81`**, vs `77–81/81` union — proving peak availability in `box10` is NOT the primary bottleneck!
