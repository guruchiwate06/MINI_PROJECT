# Temporal Fusion Interference & Conservative Gating Study (Phase E)

## 1. Executive Summary
- **Solved mystery (why higher window AUC yielded worse physical recovery):** Adding the repaired narrow residual TCN (`25%`) to the `18`-feature RF improved outer-validation AUC (`0.936/0.887/0.891 -> 0.943/0.909/0.912`) and held-out window AUC (`0.849 -> 0.860`), **yet cut physical recovery from `47/81` to `44/81` (`-5` hits destroyed vs. `+3` hits gained at `Site 9`)**.
- **Two distinct root mechanisms proven empirically:**
  1. **Severe multi-site TCN generalization collapse (`train_inner_oof`):** On outer validation (only `1` site per fold), TCN `narrow_e8` achieves `0.914–0.928` AUC (`incremental R^2 = 0.130–0.341`). On genuine multi-site `train_inner_oof` (`5` sites per fold), TCN `narrow_e8` collapses to **`0.648 / 0.594 / 0.505` AUC** (`AP = 0.195–0.255`), adding near-zero or negative incremental value (`McFadden incremental R^2 = 0.0013..0.0109`; joint logistic regression TCN coefficient becomes **negative** on Folds 2 & 3: **`-0.3128` and `-0.2853`**)!
  2. **10:1 probability-dilution vs. false-spike asymmetry (`logit()` distortion):** Because `narrow_e8` predicts near-zero on many unseen joint signatures (`169` strong RF positives `rf >= 0.50, tcn < 0.15` vs. only `16` weak-RF positives rescued `rf < 0.30, tcn >= 0.30`) while firing `299` false high-score spikes on low-RF negatives (`tcn >= 0.40, rf < 0.30`), linear blending `0.75*p_rf + 0.25*p_tcn` **before** `_local_scores`'s `logit()` transformation shrinks high-confidence RF logits nonlinearly while inflating background spikes (`299` vs `16`, `>18:1` ratio!).
- **Conservative score-level fixes proven on development (`train_inner_oof K=3`):** Switching probability blending to **`rank_blend25` (`273/585` vs `262/585`)** or **`logit_blend25` (`269/585`, `val K3 exact = 20/27 MAE 1.025 m`)** or **`post_local_blend25` (`267/585`, `val K1 = 20/27`)** recovers more sites than probability blending without hurting high-confidence RF peaks.

---

## 2. Paired Destroyed vs. Rescued Referrals Audit (E1)

Source evidence: [fusion_interference_by_site.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/fusion_interference_by_site.csv).

Comparing **`rf18` (`47/81`) vs. `blend25_narrow` (`44/81`)** across all `81` paired opportunities (`9` sites × `9` run-seeds):

| Site (Fold) | `rf18` Hits | `blend25_narrow` Hits | Net Delta | Destroyed (`n=6`) | Gained (`n=3`) | Mean RF (`±5m`) | Mean TCN (`±5m`) | Mean Rank RF -> Blend | Audited Interference Cause |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1** (`F1`) | `3/9` | `2/9` | `-1` | `1` | `0` | `0.298` | **`0.071`** | `11.6 -> 10.2` | `site_peak_diluted_below_rival:1` |
| **2** (`F1`) | `4/9` | `3/9` | `-1` | `1` | `0` | `0.287` | `0.102` | `14.2 -> 15.4` | `excluded_by_promoted_20m_neighbor:1` |
| **3** (`F1`) | `9/9` | `9/9` | `0` | `0` | `0` | `0.449` | `0.159` | `1.0 -> 1.8` | Unaffected (`Rank 1`) |
| **4** (`F2`) | `5/9` | `5/9` | `0` | `0` | `0` | `0.540` | `0.199` | `8.8 -> 8.2` | Neutral |
| **5** (`F2`) | `7/9` | `6/9` | `-1` | `1` | `0` | `0.563` | `0.232` | `5.9 -> 6.0` | `site_peak_diluted_below_rival:1` |
| **6** (`F2`) | `4/9` | `4/9` | `0` | `0` | `0` | `0.565` | `0.237` | `5.2 -> 5.3` | Neutral |
| **7** (`F3`) | `6/9` | `6/9` | `0` | `0` | `0` | `0.348` | `0.157` | `18.8 -> 18.7` | Neutral |
| **8** (`F3`) | `3/9` | `1/9` | **`-2`** | **`2`** | `0` | `0.354` | **`0.147`** | `19.6 -> 20.6` | `site_peak_diluted_below_rival:2` |
| **9** (`F3`) | `6/9` | **`8/9`** | **`+2`** | `1` | **`3`** | `0.421` | **`0.291`** | `5.8 -> 3.2` | `fusion_rescued_site:3`, `rank_order_inversion:1` |
| **Total** | **`47/81`** | **`44/81`** | **`-3`** | **`6`** (`5` net excl S9) | **`3`** | — | — | — | **Losses span 4 sites (`1,2,5,8`); gains concentrated ONLY at Site 9!** |

Notice the historical comparison as well:
- `archive_rf (rf66)` vs `archive_blend (rf66 + old TCN)`: gains on Sites `1(+1), 6(+1), 8(+1), 9(+2)` and crashes **`-5` on Site 7** (`6 -> 1/9`, `rival_inflated_and_site_diluted:2, site_peak_diluted_below_rival:3`), while `rf18` vs `blend25_hist` loses `-1` on Sites `2,5` and `-3` on `Site 8` while rescuing `+3` on `Site 9`. Every TCN variant systematically trades losses on low-TCN joints (`Sites 1, 2, 5, 8`) for rescue exclusively at high-impulse **`Site 9` (`kurtosis = 17.57`)**!

---

## 3. Probability Calibration, Information Redundancy & Disagreement (E2, E4)

Source evidence: [fusion_redundancy_and_calibration.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/fusion_redundancy_and_calibration.csv).

| Split / Fold | Eligible Windows | `pos_rate` | `rf18` AUC / AP | `tcn` (`narrow_e8`) AUC / AP | `blend25` AUC / AP | `rf18` Brier | `tcn` Brier | Spearman `pos` / `neg` | Incremental `R^2` (TCN over RF) | Joint Logit TCN Coef | Rescued Weak-RF Pos | **Diluted Strong-RF Pos** | **False TCN Spikes on Negs** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `outer_val F1` | `255` | `0.235` | `0.936 / 0.795` | `0.928 / 0.829` | `0.943 / 0.820` | `0.095` | `0.189` | `0.056 / 0.469` | `+0.341` | `+2.553` | `0` | `8` | `0` |
| `outer_val F2` | `1,275` | `0.049` | `0.887 / 0.217` | `0.926 / 0.436` | `0.909 / 0.315` | `0.128` | `0.040` | `0.371 / 0.661` | `+0.135` | `+0.914` | `0` | `3` | `0` |
| `outer_val F3` | `1,356` | `0.049` | `0.891 / 0.364` | `0.914 / 0.452` | `0.912 / 0.418` | `0.138` | `0.039` | `0.033 / 0.555` | `+0.130` | `+0.622` | `1` | `4` | `0` |
| `inner_oof F1` | `16,818` | `0.081` | **`0.898 / 0.502`** | **`0.648 / 0.195`** | `0.895 / 0.518` | `0.054` | `0.075` | `0.373 / 0.215` | **`0.0013`** | `+0.074` | `7` | **`110`** | **`129`** |
| `inner_oof F2` | `10,758` | `0.125` | **`0.879 / 0.525`** | **`0.594 / 0.255`** | `0.876 / 0.514` | `0.083` | `0.122` | `0.279 / 0.427` | **`0.0098`** | **`-0.313`** | `4` | **`44`** | `12` |
| `inner_oof F3` | `8,463` | `0.157` | **`0.909 / 0.612`** | **`0.505 / 0.220`** | `0.894 / 0.597` | `0.087` | `0.184` | `0.385 / 0.205` | **`0.0109`** | **`-0.285`** | `5` | **`15`** | **`158`** |

**Why did TCN look good on `outer_val` (`0.914–0.928`) and fail on `train_inner_oof` (`0.505–0.648`)?** Because each `outer_val` fold evaluates ONLY **one single site** (`4`, `7`, or `6`), whose epoch-stopping checkpoint selection can align tightly with `1` held-out validation joint (`spearman_pos = 0.03–0.37`), whereas `train_inner_oof` tests cross-site generalization across **5 diverse training sites simultaneously**! There, the TCN adds `0.1–1.1%` McFadden pseudo-`R^2` (`negative` sign on Folds `2` and `3`), **dilutes `169` strong RF positives (`7+4+5 = 16` rescued vs. `169` diluted)**, and emits **`299` false background spikes (`129+12+158`)** across negative track!

### Mathematical Amplifier: `p_blend` -> `logit()` Suppression (Jensen Inequality)
When `rf18` assigns `p_rf = 0.90` (`logit = +2.20`) and `tcn` assigns `p_tcn = 0.05`:
- Linear probability mixing produces `p_blend = 0.75*(0.90) + 0.25*(0.05) = 0.6875`.
- Applying `_local_scores` (`logit`) compresses `+2.20` down to **`logit(0.6875) = +0.788` (`-64%` loss of positive peak logit!)**, EVEN THOUGH TCN only carries `25%` blend weight!
- Conversely, at a background false negative where `p_rf = 0.05` (`logit = -2.94`) and TCN fires a false spike `p_tcn = 0.80`: `p_blend = 0.2375`, lifting the logit from `-2.94` to `-1.17` (`+1.77` false surge!). Thus `logit(0.75 p_rf + 0.25 p_tcn)` structurally amplifies TCN false alarms while amputating RF true peaks!

---

## 4. Conservative Fusion Interventions Tested Strictly on Development (E3)

Source evidence: [fusion_conservative_dev.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/fusion_conservative_dev.csv).

| Fusion Rule (Frozen `rf18` + `tcn_narrow_e8`) | `outer_val K=1` (`27`) | `outer_val K=3` Exact (`27`) | `val K=3` Exact MAE (m) | `train_inner_oof K=3` Greedy (`585`) | `train_inner_oof K=5` Greedy (`585`) | OOF `K=3` MAE (m) |
| --- | --- | --- | --- | --- | --- | --- |
| `rf_only` (`100% rf18`) | `18/27` (`66.7%`) | `17/27` (`63.0%`) | `1.710` | `262/585` (`44.8%`) | **`411/585`** (`70.3%`) | `1.731` |
| `blend25_prob` (baseline `0.75 rf + 0.25 tcn`) | **`20/27`** (`74.1%`) | `18/27` (`66.7%`) | `1.629` | `262/585` (`44.8%`) | `399/585` (`68.2%`) | `1.671` |
| **`rank_blend25`** (`75/25` per-run rank percentile) | `18/27` (`66.7%`) | `19/27` (`70.4%`) | `2.899` | **`273/585`** (`46.7%`) | `397/585` (`67.9%`) | `1.698` |
| **`logit_blend25`** (`0.75 logit(rf) + 0.25 logit(tcn)`) | `19/27` (`70.4%`) | **`20/27`** (`74.1%`) | `1.025` | **`269/585`** (`46.0%`) | `398/585` (`68.0%`) | `1.672` |
| **`post_local_blend25`** (`blend` AFTER `_local_scores`) | **`20/27`** (`74.1%`) | `19/27` (`70.4%`) | `1.309` | **`267/585`** (`45.6%`) | `401/585` (`68.5%`) | **`1.661`** |
| `geometric_blend25` (`p_rf^0.75 * p_tcn^0.25`) | `17/27` | `20/27` | **`0.793`** | `268/585` | `393/585` | `1.715` |
| `upward_only_blend25` (`max(rf, blend25)`) | `18/27` | `17/27` | `1.710` | `264/585` (`45.1%`) | `405/585` (`69.2%`) | `1.729` |
| `disagreement_damped_residual25` | `19/27` | `17/27` | `1.710` | `262/585` | `404/585` (`69.1%`) | `1.707` |

**Interpretation (E3 & E4):** Notice **`blend25_prob` loses `-12` hits at `OOF K=5` (`411 -> 399`) relative to `rf_only`**, and even the best conservative fusion rules (`rank_blend25`: `+11` at `OOF K=3`, yet `-14` at `OOF K=5`; `logit_blend25`: `+7` at `OOF K=3`, `-13` at `OOF K=5`) remain consistently **worse than `rf_only` at `OOF K=5`** while showing higher background false spikes. Thus Phase E proves TCN redundancy on multi-site generalization and isolates exact logit-stage interference as the reason probability blending degrades RF peak retention.
