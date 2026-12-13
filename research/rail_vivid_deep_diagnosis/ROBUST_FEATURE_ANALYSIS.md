# Robust Feature Analysis: Why the 18-Feature Set Outperforms 66 and 84 Features (Phase D1–D2)

## 1. Executive Summary
- **Fewer features outperform larger sets here NOT because simplicity magically helps, but because the `66`-feature set embeds massive inter-run speed/amplitude nuisance variance (`Channel2` std/RMS `CV ≈ 2.56–2.57`, skewness `CV = 2.31`, speed Spearman up to `0.56`) that tree splits exploit in training and fail to transfer.**
- **Combining both sets (`union_84`) severely dilutes Random Forest subspace selection (`max_features = sqrt(84)`):** Grouped out-of-fold validation permutation shows that merging `66 + 18` collapses the permutation importance of `robust18_spectral_entropy` (`mean_delta_val_ap`) from **`0.1662` down to `0.0061` (a 27x collapse!)** and turns `11` of `13` feature groups **negative** on `sum_delta_val_k1_hits` ([feature_permutation_dev.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/feature_permutation_dev.csv)).
- **Crucial nuance inside `18` features:** Even inside `robust18`, **`Channel2` (`channel2_iqr` speed `rho = -0.8136`, normalized inter-run median std = `3.950`; `channel2_mad` `rho = -0.7982`, `2.469`) is strongly speed/calibration-dependent!** Dropping `IQR` altogether (`mad_entropy_12`) beats `robust_18` on BOTH `outer_val K=1` (`20/27` vs `18/27`) and multi-site `train_inner_oof` (`AUC 0.9000` vs `0.8954`, `K=3: 271/585` vs `262/585`, `MAE 1.614` vs `1.731 m`).

---

## 2. Speed Drift, Direction Drift & Inter-Run Stability Across All 84 Features (D1–D2)

Source evidence: [feature_stability_84.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/feature_stability_84.csv) (computed strictly on Fold 1 Train + Validation negative/eligible windows — **zero test windows touched**).

### 2.1 Top Discriminative & Most Stable Features vs. Worst Nuisance-Drifting Features
| Feature (`Set`) | Dev Single AUC (`sym`) | Background Speed Spearman (`rho`) | Norm. Inter-Run Median Std (`CV`) | Direction SMD (`AtoB vs BtoA`) | Stability-to-AUC Ratio (`(AUC-0.5)/max(0.01,CV)`) | Interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| **`Channel1_band_energy_high`** (`orig66`) | **`0.7753`** | **`-0.0269`** | **`0.0260`** | `0.1855` | **`10.593`** | **Best single feature in entire 84-feature corpus:** strong high-frequency joint separation & almost zero speed/run drift! |
| **`Channel3_band_energy_high`** (`orig66`) | `0.6948` | `-0.1523` | **`0.0250`** | `0.2875` | **`7.806`** | High-frequency energy ratio on Ch3; minimal inter-run baseline shift. |
| `Channel1_spectral_centroid` (`orig66`) | `0.7163` | `-0.1540` | `0.0628` | `0.2210` | `3.444` | Clean spectral shape cue. |
| `Channel4_kurtosis` (`orig66`) | `0.5930` | `-0.2659` | `0.0375` | `0.0823` | `2.480` | Moderate impulse shape stability. |
| **`channel1_entropy`** (`robust18`) | **`0.6759`** | `-0.1544` | `0.2146` | `0.3398` | `0.820` | Normalizes Welch PSD across amplitude changes while preserving impulse flattening (`entropy` drops at broadband impacts). |
| `channel3_iqr` / `channel3_mad` (`robust18`) | `0.644 / 0.653` | `+0.337 / +0.344` | `0.311 / 0.367` | `0.494 / 0.525` | `0.464 / 0.418` | Moderately robust spread; still carries `+0.34` speed scaling. |
| **`channel2_iqr`** (`robust18`) | `0.5893` | **`-0.8136`** | **`3.9495`** | `0.4976` | `0.023` | **Strongest speed nuisance in `robust18`** (anti-correlated with target speed across runs; `CV = 3.95`!). |
| **`channel2_mad`** (`robust18`) | `0.6499` | **`-0.7982`** | **`2.4689`** | **`0.8463`** | `0.061` | Carries massive run/speed/direction shift (`SMD = 0.85`). |
| `Channel2_std` / `Channel2_rms` (`orig66`) | `0.588 / 0.593` | `-0.196 / -0.217` | **`2.568 / 2.560`** | `0.136 / 0.120` | `0.034 / 0.036` | Extreme inter-run calibration variance on Ch2. |
| `Channel1_mean` (`orig66`) | `0.5424` | `+0.3670` | `0.8118` | `0.6332` | `0.052` | DC offset drift across traversals (`zero` true physical signal for AC joint impacts). |

### 2.2 Does Normalized Welch Spectral Entropy Suppress Nuisance Amplitude?
**Confirmed empirically with two qualifiers:**
1. On Channels `1, 3, 4, 5, 6`, Welch spectral entropy exhibits low speed correlation (`|rho| = 0.048–0.228`) and low inter-run median shift (`CV = 0.195–0.249`, **`7–16x` smaller inter-run shift than `Channel2` amplitude/RMS `2.56` or `channel2_iqr` `3.95`**), while retaining strong single-feature discrimination on `Channel1` (`AUC = 0.676`).
2. However, normalized PSD entropy **alone** (`entropy_only_6`: `oof_auc = 0.6708`, `oof_k3 = 183/585`, `val K=1 = 7/27`) is weak because it discards impact magnitude; its real mechanism is **multiplicative complementarity with robust spread (`IQR`/`MAD`)**: combining `mad + entropy` (`12` features) jumps from `oof_k3 = 257 -> 271/585` and `val K=1 = 12 -> 20/27` (`val AP 0.286 -> 0.467`)!

---

## 3. Grouped Out-of-Fold Permutation Evidence (D1)

Source evidence: [feature_permutation_dev.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/feature_permutation_dev.csv) (permutes entire feature groups on held-out validation folds across all `9` outer models — never raw MDI impurity).

| Model | Feature Group (`n_feats`) | Mean Validation `Delta AP` | Mean Validation `Delta AUC` | Sum `Delta Val K=1 Hits` | Diagnosis |
| --- | --- | --- | --- | --- | --- |
| **`rf18`** | `robust18_spectral_entropy` (`6`) | **`+0.1662`** | `+0.0954` | **`+3.0`** | Highest AP contributor on `rf18`. |
| **`rf18`** | `robust18_iqr` (`6`) | `+0.1392` | **`+0.1168`** | **`+3.6`** | Highest AUC and `K=1` contributor when `66` nuisance feats are absent. |
| **`rf18`** | `robust18_mad` (`6`) | `+0.1423` | `+0.1049` | **`+3.0`** | Balanced AP/AUC/localization contribution. |
| **`rf66`** | `orig_other_band_energy_high` (`6`) | **`+0.2490`** | **`+0.1787`** | **`+5.6`** | **Almost all of `rf66`'s useful skill comes from these `6` high-band ratio features!** |
| **`rf66`** | `orig_other_skewness` (`6`) | `+0.0441` | `+0.0136` | `+1.2` | Weak positive contribution. |
| **`rf66`** | `orig_other_spectral_centroid` (`6`) | `+0.0217` | `+0.0008` | `+1.0` | Marginal AP gain. |
| **`rf66`** | `orig_location_extrema` (`6`) | `+0.0389` | `+0.0255` | **`-1.0`** | **Harmful at `K=1` (`-1.0` net hits) due to DC/baseline drift!** |
| **`rf66`** | `orig_shape_impulsiveness` (`6`) | `+0.0274` | `+0.0090` | **`-1.0`** | Hurt Top-1 localization (`high background kurtosis`). |
| **`rf66`** | `orig_other_band_energy_mid` (`6`) | `+0.0089` | `-0.0013` | **`-0.4`** | Near-zero / slightly harmful. |
| **`rf84`** | `orig_other_band_energy_high` (`6`) | **`+0.1650`** | `+0.0950` | **`-0.4`** | Still helps AP/AUC, yet hurts `K=1` ranking due to nuisance trees! |
| **`rf84`** | `robust18_iqr` (`6`) | `+0.0378` (dropped `3.7x`!) | `+0.0279` | **`-1.0`** | Diluted by correlated `std/rms/mad` splits. |
| **`rf84`** | `robust18_mad` (`6`) | `+0.0413` (dropped `3.4x`!) | `+0.0233` | **`-1.2`** | Diluted by correlated amplitude features. |
| **`rf84`** | **`robust18_spectral_entropy`** (`6`) | **`+0.0061`** (**`-96.3%` collapse!**) | **`-0.0002`** | **`-0.4`** | **Smoked out by split-variable subsampling (`sqrt(84) = 9` vs `sqrt(18) = 4`) + greedy redundant trees on `std/location/band` features!** |
| **`rf84`** | `orig_other_band_energy_low..skew` (`54`) | `-0.0067` to `+0.0254` | `-0.0029` to `+0.0143` | **`-1.4` to `+0.6`** | **11 of 13 groups in `rf84` give negative `Delta K=1`** (`permuting them IMPROVES Top-1 validation hits`!). |
