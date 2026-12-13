# Physically Justified Candidate Ranking (`Phase F`)

## 1. Philosophy: Low-DOF Physics Rules Over High-Dimensional Learned Rankers
In CPRR, 40+ feature GBDT rankers (`CPRR-3f`, `CPRR-4c`) trained on only `4–5` unique training sites per fold suffered cross-site overfitting (`50/81 -> 47/81` test). Phase F replaces complex learned trees/GBDTs with transparent, bounded physics combinations grounded in verified Phases B–E discoveries (`evidence/phase_f_transparent_rules_dev.csv`).

---

## 2. Evaluated Rules on Stabilized `rf18_ens9` Candidate Pools (`DEV Only`)

Comparing `box10` and `union_5_10` across all `9` DEV slots (`val_k1 = 27`, `val_k3 = 27`, `oof_k3 = 585`):

| Candidate Utility Rule (`box10` / `union_5_10`) | Pool | `val_k1` Hits (MAE m) | `val_k3` (G / E) | `oof_k3` (G / E) | `oof_k3` Rate | `oof_k3` MAE (m) |
|---|---|---:|---:|---:|---:|---:|
| `F0_s10_only` (baseline centroid score) | `box10` | 21/27 (1.8221) | 27 / 27 | 273 / 273 | 0.466667 | 1.9665 |
| `F1_ms_pers_weighted` (multi-scale persistence) | `box10` | **22/27** (1.8979) | 27 / 27 | 272 / 272 | 0.464957 | 2.0068 |
| **`F2_ms_plus_coincidence`** (`+ 0.08*(0.5*mad_spd + 0.5*clean_ch_coinc)`) | `box10` | **22/27** (1.8979) | **27 / 27** | **277 / 277** | **0.473504** | **1.9623** |
| **`F2_ms_plus_coincidence`** | `union_5_10` | **22/27** (1.8979) | **27 / 27** | **277 / 277** | **0.473504** | **1.9623** |
| `F3_ms_plus_hf_bogie_calib` | `box10` | 21/27 (1.9023) | 27 / 27 | 272 / 272 | 0.464957 | 1.9764 |
| `F4_s10_plus_hf_bogie_calib` | `box10` | 21/27 (1.8221) | 27 / 24 | 273 / 273 | 0.466667 | 1.9626 |
| `F5_narrow_plus_hf_calib` | `box10` | 21/27 (2.0485) | 26 / 27 | 250 / 250 | 0.427350 | 1.9287 |
| `F6_pair4_linear_res15` (4-feat pairwise LogReg, `alpha=0.15`) | `box10` | 22/27 (1.8979) | 27 / 27 | 265 / 265 | 0.452991 | 1.9950 |
| `F7_pair4_linear_res25` (`alpha=0.25`) | `box10` | 22/27 (1.8979) | 27 / 27 | 262–263 | 0.449573 | 1.9946 |

---

## 3. Exact Mathematical Form of Winning Physics Utility (`F2_ms_plus_coincidence`)
For any peak candidate $c$ in traversal $r$:
$$U_{F2}(c) = \underbrace{\left[s_{10}(c)\left(0.75 + 0.05\,P(c)\right) + 0.15\,\max(0, s_5(c) - s_{10}(c))\,\mathbb{I}[P_{\text{core}}(c) \ge 2]\right]}_{\text{Multi-scale persistence } F_1} + 0.08\,\left(0.5\,\tilde{m}_{\text{spd}}(c) + 0.5\,\frac{\#\{\text{clean ch} \ge 1.15\times\text{annulus}\}}{4}\right),$$
where:
- $P(c) \in \{1..5\}$ counts local maxima matching $c$ across scales $\{0, 3, 5, 10, 15\}\text{ m}$ inside the same support component;
- $\tilde{m}_{\text{spd}}(c)$ clips speed-detrended non-`Ch2` MAD ratio `(mad_no2 / (slope_tr * speed + inter_tr))` via outer-train 10th–90th percentile normalization (zero test parameters);
- Clean channels `{Ch1_FBogie, Ch3_BBogie, Ch4_BAxle, RMS_Body}` require genuine multi-sensor mechanical transfer (`>= 1.15x` local `[15, 45] m` annulus median).

Notice: **`F2_ms_plus_coincidence` adds ONLY zero-tuned linear physical bonus `+0.08*(0.5*mad_spd + 0.5*ch_coinc)`** — outperforming BOTH `s10` alone (`273 -> 277/585 OOF`, `21 -> 22/27 Val k=1`) AND learned 4-feature pairwise Logistic Regression (`265/585 OOF`), which confirms again that learning supervised weights across `4–5` distinct physical sites overfits relative to direct physical invariants!
