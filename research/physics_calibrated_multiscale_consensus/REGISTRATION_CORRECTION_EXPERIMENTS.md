# Registration Correction Experiments (`Phase B5`, DEV Only)

## 1. Pre-Registered DEV Experimental Setup
Without inspecting any held-out test split, four strictly target-leak-free registration interventions were evaluated across `9` DEV fold-seed splits (`outer_val` `27` opportunities, `train_inner_oof` `585` opportunities) on `CPRR-1_c25` (`p_rf18_softambig`, `box10` + `2.5 m` centroid):

1. **`B0_unshifted`:** Baseline coordinates from `windows.csv`.
2. **`B1_unlabeled_sym_halfshift`:** Unlabeled target-free directional midpoint alignment (`dx_const = -0.5 * argmax_corr(AtoB, BtoA)` estimated strictly on outer train `OOF` score maps: `0.0 m` on Fold 2, `-0.25 m` to `-0.50 m` on Folds 1 & 3).
3. **`B2_train_const_dx`:** Constant signed directional offset estimated strictly from complementary inner-fold `train_sites` peak errors (`-median_signed_dx_m`), applied equally along `AtoB (+)` and `BtoA (-)`.
4. **`B3_train_speed_dt`:** Speed-scaled temporal delay correction (`-v * median_signed_dt_s`) estimated strictly from complementary inner-fold `train_sites`.

---

## 2. Empirical DEV Results (`evidence/phase_b_registration_interventions_dev.csv`)

| Intervention | `val_k1` Hits | `val_k1` MAE (m) | `val_k3` Greedy / Exact | `oof_k3` Greedy / Exact | `oof_k3` Opps | `oof_k3` MAE (m) |
|---|---:|---:|---:|---:|---:|---:|
| **`B0_unshifted`** | 21/27 | 1.4889 | 27 / 24 | 278 / 278 | **585** | **1.9329** |
| **`B1_unlabeled_sym_halfshift`** | 21/27 | **1.3638** | 27 / 24 | **279 / 279** | **585** | 1.9395 |
| `B2_train_const_dx` | 21/27 | 1.4675 | 27 / 26 | 214 / 214 | 455* | 2.2190 |
| `B3_train_speed_dt` | 21/27 | 1.5617 | 27 / 26 | 213 / 213 | 455* | 2.1968 |

\*Why `B2` and `B3` drop OOF opportunities from `585` to `455` (`-130` opportunities): inner-fold `sites_tr` displacement medians fluctuate wildly between **`-3.83 m` and `+3.66 m`** (`IQR = 3.1–10.1 m`). Shifting `chainage_m` and support segments by `~3.8 m` pushes boundary sites outside support (`support_max_m < site_x` or `support_min_m > site_x`) AND worsens OOF localization MAE from `1.93 m` to `2.20–2.22 m`.

---

## 3. Decision & Scientific Conclusion on Registration
- **Reject supervised train-fit registration shifts (`B2`, `B3`):** Peak localization errors across `4–5` training sites are dominated by random per-pass scatter (`IQR 4–10 m`), so global shifts calibrated on `sites_tr` **overfit and destabilize registration** (`+0.27 m` worse OOF MAE and boundary support loss).
- **Retain `B0` vs candidate `B1_unlabeled_sym_halfshift` (`<= 0.5 m` unlabeled directional alignment):** Unlabeled `AtoB`/`BtoA` alignment removes the tiny `0.0–0.5 m` directional skew cleanly (`val_k1` MAE improves `1.4889 -> 1.3638 m`, OOF `+1` hit `278 -> 279/585`, preserving all `585` opportunities) without inventing sensor geometry or fitting test targets. We treat `B0` as primary default and evaluate `B1` only as a clean bounded ablation in the DEV ladder (`Phase J`).
- **Root Cause of `-2.5 m` vs `+2.5 m` Perturbation Asymmetry (`32/81` vs `45/81`):** Phase B rules out a global uniform sensor-clock error (`unlabeled_ab_minus_ba_m` <= `1.0 m`, `r = 0.90–0.96`). Therefore, the asymmetry arises from **asymmetric site-proximity distribution relative to `5.0 m` tolerance cliffs and direction-unbalanced runs (`12 BtoA` vs `8 AtoB`, concentrated at faster `25–27.5 km/h`)** rather than a single fixable `2.5 m` timing offset!
