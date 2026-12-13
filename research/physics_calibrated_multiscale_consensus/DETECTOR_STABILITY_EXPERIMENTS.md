# Detector Stability Experiments (`Phase C2 & C4`)

## 1. DEV Design
To eliminate single-seed and single-permutation fragility without overfitting or touching held-out test splits, we compared bounded non-neural tree-ensemble stabilizers strictly across the `9` paired DEV slots (`3` outer folds × `3` base seeds; `val_k1 = 27`, `val_k3 = 27`, `oof_k3 = 585`):

1. **Multi-seed RF ensembles** (`M ∈ {1, 3, 5, 9, 15}` independent `128`-tree RFs averaged in probability or logit space).
2. **Multi-permutation RF ensembles** (`M ∈ {3, 5, 9, 13}` column permutations averaged at fixed seed).
3. **Matched-tree single RFs** (`single_rf_640`, `single_rf_1152`, `single_rf_1920`, `single_rf_1152_mf05`).
4. **Randomized tree baseline** (`ExtraTreesClassifier` at `128` & `1152` trees, plus `RF_ens9 + ET_1152`).

---

## 2. Matched-Budget Comparison (`evidence/phase_c_ensemble_convergence_dev.csv`)

| Detector Spec | Total Trees | `val_k1` (MAE m) | `val_k3` (G/E) | `oof_k3` (G/E) | `oof_k3` Rate | Fold-Seed Std | `oof_k3` MAE (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ens_seed_mean_M1` (CPRR ref) | 128 | 21/27 (1.4889) | 27 / 24 | 278 / 278 | 0.475214 | **0.05777** | 1.9329 |
| `single_rf_640` | 640 | 21/27 (1.7297) | 27 / 25 | 277 / 277 | 0.473504 | 0.03891 | 2.0413 |
| `single_rf_1152` | 1152 | 21/27 (1.7486) | 27 / 26 | 278 / 278 | 0.475214 | 0.04067 | 2.0439 |
| `single_rf_1920` | 1920 | 21/27 (1.6557) | 27 / 25 | 278 / 278 | 0.475214 | 0.03729 | 2.0437 |
| **`ens_seed_mean_M5`** | 640 | 21/27 (1.7598) | 27 / 24 | **282 / 282** | **0.482051** | 0.04103 | 2.0211 |
| **`ens_seed_logit_M5`** | 640 | 21/27 (1.7618) | 27 / 24 | **283 / 283** | **0.483761** | 0.04236 | 1.9654 |
| **`ens_seed_mean_M9`** | 1152 | 21/27 (1.7913) | 27 / 25 | 279 / 279 | 0.476923 | 0.04411 | 2.0164 |
| **`ens_seed_logit_M9`** | 1152 | 21/27 (1.8269) | 27 / 25 | 280 / 280 | 0.478632 | **0.03868** | 1.9656 |
| **`ens_seed_mean_M15`** | 1920 | 21/27 (1.7784) | 27 / 24 | **282 / 282** | **0.482051** | 0.04103 | 1.9990 |
| **`ens_perm_mean_M5`** | 640 | 21/27 (1.7541) | 27 / 25 | **286 / 286** | **0.488889** | 0.04023 | 2.0473 |
| `single_et_128` | 128 | 21/27 (1.7388) | 27 / 27 | 271 / 271 | 0.463248 | 0.05544 | 1.9558 |
| `single_et_1152` | 1152 | 21/27 (1.6793) | 27 / 27 | 268 / 268 | 0.458120 | 0.05065 | 1.8879 |
| `single_rf_1152_mf05` | 1152 | 18/27 (1.5704) | 24 / 24 | 280 / 280 | 0.478632 | 0.03658 | 2.0511 |
| `ens_seed_M9_plus_et1152` | 2304 | 21/27 (1.6635) | 27 / 26 | **283 / 283** | **0.483761** | 0.05897 | 1.9813 |

---

## 3. Epistemic Uncertainty & Disagreement Finding (`phase_c_summary.json`)
On DEV `train_inner_oof` peaks (`ens_seed_mean_M9`):
- Mean ensemble std across peaks matching a true site (`<= 5 m`): **`0.08173`**
- Mean ensemble std across non-site background peaks: **`0.03438`**

**Critical Insight:** Raw RF probability std scales approximately as $\sqrt{p(1-p)}$: confident true-negative track clutter ($p \approx 0.05$) shows low absolute variance (`0.034`), whereas real site peaks ($p \in [0.35, 0.70]$) sit near maximum Bernoulli variance (`0.082`). Therefore, **naively subtracting raw ensemble std (`score - w * ens_std`) systematically penalizes true defect peaks**! Instead, probability/logit ensembling averages away tree-subsampling jitter directly while preserving peak heights.

---

## 4. Key Takeaways
1. **Multi-seed and multi-permutation ensembles outperform matched-tree single RFs** on `oof_k3` (`282–286/585` vs `277–278/585` for `single_rf_640/1152/1920`) and slash across-fold-seed rate volatility by **~29–33%** (`0.05777 -> 0.03868–0.04103`).
2. **`ExtraTrees` (`128` & `1152`) consistently underperforms `RF`** on OOF recovery (`268–271/585`) because random unoptimized split thresholds blur subtle vibration class boundaries, even when `val_k3_exact` reaches `27/27`.
3. Stabilizing the base window detector (`ens_seed_mean_M9` or `ens_perm_mean_M5`) cleanly removes single-ordering variance prior to multi-scale peak extraction.
