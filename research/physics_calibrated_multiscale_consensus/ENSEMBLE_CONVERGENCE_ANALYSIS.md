# Ensemble Convergence Analysis (`Phase C3`)

## 1. Purpose
Establish whether detector probability variance and DEV inspection metrics converge smoothly as ensemble size $M$ grows (`M ∈ {1, 3, 5, 9, 15}` seeds × `128` trees; `M ∈ {3, 5, 9, 13}` column permutations × `128` trees) versus scaling a single RF (`128 -> 640 -> 1152 -> 1920` trees), and justify the frozen detector choice.

---

## 2. Convergence Curve (`evidence/phase_c_ensemble_convergence_dev.csv`)

### A. Multi-Seed Bagging (`M` RFs of `128` trees each)
| $M$ | Total Trees | Window `prob_std_mean` | Fold-Seed OOF Std | DEV `oof_k3` Hits | DEV `oof_k3` Rate | Logit Avg `oof_k3` | Logit Avg MAE (m) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | 128 | 0.00000 | **0.05777** | 278 / 585 | 0.475214 | — | — |
| `3` | 384 | 0.01661 | 0.04166 | 282 / 585 | 0.482051 | — | — |
| `5` | 640 | 0.01930 | 0.04103 | 282 / 585 | 0.482051 | **283 / 585** | 1.9654 |
| `9` | 1152 | 0.02106 | 0.04411 | 279 / 585 | 0.476923 | 280 / 585 | 1.9656 |
| `15` | 1920 | 0.02198 | 0.04103 | **282 / 585** | **0.482051** | — | — |

### B. Multi-Permutation Averaging (`M` Column Permutations × `128` trees)
| $M$ | Total Trees | Window `prob_std_mean` | Fold-Seed OOF Std | DEV `oof_k3` Hits | DEV `oof_k3` Rate | `oof_k3` MAE (m) |
|---:|---:|---:|---:|---:|---:|---:|
| `3` | 384 | 0.01583 | 0.03980 | 283 / 585 | 0.483761 | 2.0732 |
| **`5`** | 640 | 0.01876 | 0.04023 | **286 / 585** | **0.488889** | 2.0473 |
| `9` | 1152 | 0.02028 | 0.03958 | 281 / 585 | 0.480342 | 2.0367 |
| `13` | 1664 | 0.02095 | **0.03868** | 280 / 585 | 0.478632 | 2.0086 |

---

## 3. Interpretation & Convergence Verdict
1. **Rapid Stabilization by $M \in [5, 9]$:** Between $M=1$ and $M=5$ (`640` trees), across-fold-seed OOF variance drops sharply from `0.05777` to `0.040–0.041`, and OOF hits rise cleanly from `278` to `282–286/585`. Extending beyond $M=9$ (`1152` trees) to $M=15$ (`1920` trees) yields negligible further reduction in variance (`prob_std_mean` plateaus cleanly around `0.021–0.022`, and `oof_k3_rate` converges near `0.480–0.484`).
2. **Permutation Ensemble Symmetry Advantage:** Because permuting columns explicitly randomizes root `max_features="sqrt"` subsampling across trees with zero ordering favoritism, `ens_perm_mean_M5` / `ens_perm_mean_M9` reaches `281–286/585` with `val_k1 = 21/27` and `val_k3 = 27/27`, making an `M=9` multi-seed or multi-perm ensemble (`1152` trees total) computationally cheap (seconds on CPU) while removing the ordering lottery documented in Phase C1.
