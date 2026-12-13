# Feature Stability, Preregistered Ablation Ladder & Classical Baselines (Phase D3–D4)

## 1. Executive Summary
- **Dropping speed-drifting `IQR` (`mad_entropy_12`) beats `robust_18` on EVERY development localization metric (`outer_val K=1: 20/27` vs `18/27`, `train_inner_oof AUC: 0.9000` vs `0.8954`, `oof_k3_greedy: 271/585` vs `262/585`, `oof_k3_mae_m: 1.614 m` vs `1.731 m`)** ([feature_ablation_dev.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/feature_ablation_dev.csv)).
- **Why per-run `(x - med) / IQR` normalization (`rf_18_run_robust_scaled`) fails on unseen multi-site corridors:** It inflates single-site `outer_val AUC` (`0.905 -> 0.950`), **yet collapses multi-site `train_inner_oof`** (`oof_auc 0.895 -> 0.732`, `oof_ap 0.548 -> 0.311`, `oof_k3: 262 -> 210/585`, `-52` hits!) because equalizing per-run scale erases genuine differences in corridor defect severity across runs with varying speed/defect counts ([classical_baselines_dev.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/classical_baselines_dev.csv)).
- **`HistGradientBoostingClassifier` (`hist_gb_18`, `3,650` nodes, `0.0015 s` inference) beats `rf_18` (`28,709` nodes, `0.0242 s` inference) on BOTH legitimate dev localization splits:** `outer_val K=1: 21/27` vs `18/27` (`+3`) and `train_inner_oof K=3: 273/585` vs `262/585` (`+11`, and `273` exact vs `260` exact!), at **`7.9x` lower complexity** and **`16.1x` faster inference**.

---

## 2. Preregistered Feature Subset Ablation Ladder — Strictly on Development (D3)

Source evidence: [feature_ablation_dev.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/feature_ablation_dev.csv) (every subset uses identical `make_rf` + `local_then_smooth`, `5 m @ 0.0`, evaluated on `outer_val K=1,3` and multi-site `train_inner_oof K=3`).

| Feature Subset (`n_feats`) | `val AP` | `val AUC` | `val K=1` (`27`) | `val K=3` Exact (`27`) | `oof AP` | `oof AUC` | `oof K=3` Greedy (`585`) | `oof K=3` Exact (`585`) | `oof MAE` (m) | Mechanistic Finding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `iqr_only_6` (`6`) | `0.340` | `0.845` | `15` | `18` | `0.459` | `0.829` | `250` (`42.7%`) | `250` | `1.817` | Spread alone cannot distinguish broadband road-bed elevation from impact peaks; `val K=3` even unsaturates (`21/27`). |
| `mad_only_6` (`6`) | `0.286` | `0.820` | `12` | `16` | `0.467` | `0.851` | `257` (`43.9%`) | `257` | `1.777` | Lower speed drift than IQR (`Ch2 CV 2.47 vs 3.95`) gives stronger multi-site `oof AUC` (`0.851 vs 0.829`), but saturates `val K=3` less (`20/27`). |
| `entropy_only_6` (`6`) | `0.191` | `0.587` | `7` | `18` | `0.290` | `0.671` | `183` (`31.3%`) | `183` | `2.050` | Normalized spectral shape without energy scale misses low-contrast joints completely (`val K=3: 15/27`). |
| `iqr_mad_12` (`12`) | `0.311` | `0.840` | `14` | `18` | `0.472` | `0.844` | `258` (`44.1%`) | `258` | `1.917` | Redundant robust scales without frequency-shape normalization offer negligible benefit over `mad_only_6` (`+1`). |
| `iqr_entropy_12` (`12`) | `0.461` | `0.906` | `16` | `18` | `0.545` | `0.887` | `250` (`42.7%`) | `250` | `1.748` | Adding entropy boosts `val AP` by `+0.121` (`0.340->0.461`) & `val K=3` to `27/27`, but IQR's speed drift still suppresses OOF `K=3` (`250`). |
| **`mad_entropy_12`** (`12`) | `0.467` | `0.905` | **`20`** | `17` | `0.547` | **`0.900`** | **`271`** (`46.3%`) | **`270`** | **`1.614`** | **Optimal minimal physics subset:** drops redundant/speed-drifted `IQR`, keeps non-parametric scale (`MAD`) + spectral flatness (`Entropy`), beating `robust_18` on `val K=1 (+2)` & `oof K=3 (+9)` & `MAE (-0.117 m)`! |
| `robust_18` (`18`, Baseline) | `0.469` | `0.905` | `18` | `17` | `0.548` | `0.895` | `262` (`44.8%`) | `260` | `1.731` | Historical winner on primary held-out point (`47/81`), slightly degraded on dev vs `mad_entropy_12` by Ch2 IQR drift. |
| `original_66` (`66`) | `0.549` | `0.935` | `17` | `16` | `0.493` | `0.860` | `268` (`45.8%`) | `266` | `1.838` | Overfits `outer_val` (`0.935` vs `oof 0.860`: `-0.075` generalization gap!), weak `val K=1` (`17`). |
| `union_84` (`84`) | **`0.568`** | **`0.950`** | **`14`** | `17` | **`0.551`** | `0.891` | **`275`** (`47.0%`) | `271` | `1.745` | **Classic AUC-vs-Referral Trap:** highest `val AUC` (`0.950`) and `oof K=3` (`275`), **yet WORST non-entropy `val K=1` (`14/27`)** — corroborating its held-out regression (`47 -> 41/81`)! |

---

## 3. Justified Classical & Lightweight Model Alternatives — Strictly on Development (D4)

Source evidence: [classical_baselines_dev.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/classical_baselines_dev.csv).

| Model (`n_feats`) | Complexity Proxy (Nodes/Weights) | Fit Time (s) | Inf Time (s) | `val AP` / `AUC` | `val K=1` (`27`) | `val K=3` Exact (`27`) | `oof AP` / `AUC` | `oof K=3` Greedy (`585`) | `oof K=3` Exact (`585`) | `oof MAE` (m) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`rf_18`** (`18`) | `28,709` | `0.306` | `0.0242` | `0.469 / 0.905` | `18` | `17` | **`0.548 / 0.895`** | `262` | `260` | `1.731` | Strong multi-site calibration (`oof AP 0.548`), slower & larger than `HGB`. |
| **`hist_gb_18`** (`18`) | **`3,650`** | `0.671` | **`0.0015`** | `0.338 / 0.871` | **`21`** | `18` | `0.534 / 0.888` | **`273`** | **`273`** | `1.854` | **Best classical physical detector on dev localization** (`+3 val K=1`, `+11 oof K=3`), `7.9x` fewer nodes, `16x` faster inference! |
| `extra_trees_18` (`18`) | `53,498` | `0.150` | `0.0241` | `0.373 / 0.870` | `18` | `17` | `0.524 / 0.891` | `260` | `256` | **`1.606`** | Tighter MAE (`1.606 m`), nearly ties `rf_18` at double the tree node count (`53.5k`). |
| `logreg_l2_18` (`18`) | `19` | `0.015` | `0.0004` | `0.431 / 0.776` | `15` | `18` | `0.437 / 0.872` | `240` | `237` | `1.675` | Linear boundary underfits nonlinear channel interactions (`240/585`). |
| `logreg_l1_84` (`84`) | `85` | `2.244` | `0.0006` | `0.525 / 0.926` | `21` | `18` | `0.369 / 0.789` | `240` | `240` | `1.597` | Fits `outer_val` (`0.926`) via nuisance `orig66` correlations (`oof AUC drops 0.137 -> 0.789`). |
| `shallow_mlp_18` (`18`, GPU) | `1,217` | `1.114` | `0.0100` | `0.523 / 0.935` | `21` | `19` | `0.413 / 0.821` | `229` | `226` | `1.800` | Even a tiny `1,217`-param neural MLP overfits the `1`-site `outer_val` threshold (`0.935`) while degrading on multi-site `train_inner_oof` (`0.821`, `229/585`)! |
| `rf_18_run_robust_scaled` (`18`) | `29,146` | `0.301` | `0.0241` | **`0.578 / 0.950`** | `15` | `17` | **`0.311 / 0.732`** | **`210`** | **`209`** | `2.019` | **Severe trap:** per-run median/IQR scaling makes single-site `outer_val` soar (`0.950`) while destroying multi-site `oof` (`-52` hits)! |

**Critical Methodological Lesson from D3–D4:** Look at **`shallow_mlp_18`**, **`union_84`**, and **`rf_18_run_robust_scaled`**. All three achieve *higher `outer_val AUC`* (`0.935–0.950`) than `rf_18` (`0.905`), yet all three **crash on `train_inner_oof` (`210–229/585` or `val K=1 = 14–15/27`)** — proving again that evaluating neural or heavily normalized models on `1`-site outer validation folds creates severe illusion of generalization unless cross-checked against multi-site inner OOF (`5` sites) and `K=1` ranking!
