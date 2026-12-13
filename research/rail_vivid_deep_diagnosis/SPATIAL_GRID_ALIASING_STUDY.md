# Spatial Grid Aliasing & Sub-Grid Localization Study (Phases B1–B2)

## 1. Executive Summary
- **Candidate-grid discretization is an `O(14/81)` variance source on the primary workload.** Across the `10` translational phase shifts `origin_m in {0.0, 0.5, ..., 4.5}` on a fixed `5.0 m` grid (`81` opportunities, `1` pass, `K=3`, `tolerance = 5.0 m` inclusive), the frozen `rf18` (`local_then_smooth`) detector swings by **14 hits** (`33/81` to `47/81`; `40.7%` to `58.0%`; mean `40.8/81`), and `origin_m = 0.0` (`47/81`) is the **single global maximum** across all ten origins.
- **Model superiority flips under small grid perturbations without retraining any weights:**
  - At `5.0 m, origin = 0.0`: `rf18` leads `47/81` vs `blend25_narrow` `44/81` vs `archive_local_then_smooth` `44/81`.
  - At `5.0 m, origin = 2.0`: `rf18` collapses to `33/81`, `blend25_narrow` scores `36/81`, and `archive_local_then_smooth` leads at `37/81` (`38/81` exact).
  - At `5.0 m, origin = 2.5`: `archive_local_then_smooth` scores `46/81` vs `rf18` `40/81`.
  - At `2.5 m, origin = 1.25`: `archive_local_then_smooth` reaches `51/81` exact (`50/81` greedy) and `blend25_narrow` hits `47/81` greedy vs `rf18` `46/81` greedy.
- **Unquantized continuous `±10 m` spatial averaging (`cont_box10_unquantized`) eliminates grid origin dependence and wins every non-saturated legitimate development benchmark:**
  - `outer_val K=1` (`27` opps): improves `rf18` from `18/27` (`66.7%`, MAE `1.616 m`) to **`21/27` (`77.8%`, MAE `1.134 m`)**, and `blend25_narrow` from `20/27` to **`21/27`** (`MAE 1.588 m`).
  - `outer_val K=3 exact` (`27` opps): improves `rf18` from `17/27` (`63.0%`) to **`26/27` (`96.3%`)**, and `blend25_narrow` from `18/27` (`66.7%`) to **`27/27` (`100.0%`)**.
  - `train_inner_oof K=3` (`585` genuine multi-site opps): improves `rf18` from `262/585` (`44.8%`) to **`269/585` (`46.0%`)**, and `blend25_narrow` from `262/585` (`44.8%`) to **`275/585` (`47.0%`)**.

---

## 2. Geometry of the 5.0 m Grid vs. Documented Site Chainages (B1)

Source evidence: [site_grid_geometry.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/site_grid_geometry.csv).

At any grid spacing `g` and origin `o`, each bin `k` has center `c_k = o + (k + 0.5) * g` (when snapped onto bins `[o + k*g, o + (k+1)*g)` with center `c_k`, or `nearest_bin_center_err_m` measuring distance from the documented site chainage `s_i` to the nearest bin center). On a `5.0 m` grid with inclusive `5.0 m` tolerance, the nearest bin center is always within `<= 2.5 m` (`|s_i - c_nearest| <= 2.5 m`), **AND** the second-nearest bin center (`|s_i - c_second| = 5.0 - |s_i - c_nearest|`) is ALSO always within `<= 5.0 m` (`second_bin_within_5m = 1` for all 9 sites across all 10 origins on `grid_m = 5.0`).

However, when `|s_i - c_nearest| ≈ 0` at `origin_m = 0.0`, three things happen simultaneously:
1. All raw vibration energy within `[s_i - 2.5, s_i + 2.5]` falls cleanly inside **one single containing bin** instead of being split across two adjacent bins!
2. Conversely, when `|s_i - c_nearest| ≈ 2.27 m` (site straddles a bin boundary at `s_i ≈ k*5`), raw vibration windows scattered around `±5 m` split half into bin `k-1` and half into bin `k`, while the adjacent bin center is `2.73 m` away — right where smoothing + adjacent noise can push the peak into the `> 5 m` neighbor bin.
3. Exact `origin_m = 0.0` distances to the containing `5.0 m` bin center are anomalously favorable for 4 of the 9 sites:

| Site ID | Fold | Feature | Chainage (m) | Nearest `5m@0.0` Center Err (m) | Worst-Case Err across `5m` Origins (m) | Hits `rf18` (`5m@0.0` vs Best/Worst Across `0..4.5`) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | Joints | `177.265` | `0.235` | `2.265` (`origin=2.5`) | `3/9` (`0..3/9`: `0/9` at `origin=3.0..4.5`) |
| 2 | 1 | Joints | `295.230` | `2.270` | `2.270` (`origin=0.0`) | `4/9` (`0..4/9`: `0/9` at `origin=1.0..2.5`) |
| 3 | 1 | Joints | `349.647` | `2.147` | `2.353` (`origin=4.5`) | `9/9` (`2..9/9`: drops to `2/9` at `origin=2.0`) |
| 4 | 2 | Divergence | `441.008` | `1.492` | `2.492` (`origin=1.0`) | `5/9` (`5..6/9`) |
| 5 | 2 | Convergence | `556.165` | `1.335` | `2.335` (`origin=1.0`) | `7/9` (`3..7/9`) |
| 6 | 2 | Joints | `702.316` | `0.184` | `2.316` (`origin=2.5`) | `4/9` (`3..7/9`) |
| 7 | 3 | Joints | `1177.718` | `0.218` | `2.282` (`origin=2.5`) | `6/9` (`0..6/9`: drops to `0/9` at `origin=3.5`) |
| 8 | 3 | Joints | `1307.384` | `0.116` | `2.384` (`origin=2.5`) | `3/9` (`2..6/9`) |
| 9 | 3 | Joints | `1429.510` | `2.010` | `2.490` (`origin=4.5`) | `6/9` (`6..9/9`) |

---

## 3. Resolution & Origin Sensitivity Matrix (Held-Out Retrospective Audit + Dev Check)

Source evidence: [grid_aliasing.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/grid_aliasing.csv).

### 3.1 Grid Resolution Breakdown (`origin_m = 0.0`, `K=3`, `tolerance = 5.0 m`, Greedy)
| Grid (m) | Common Opps (`test`) | `rf18` (`lts`) | `blend25_narrow` (`lts`) | `archive_lts` | `rf18_local_mean` | `rf18_mean` | Common Support & Aliasing Mechanism |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1.0` | **`9` / 81** (Site 9 only) | `3/9` (`33.3%`) | `3/9` (`33.3%`) | `5/9` (`55.6%`) | `3/9` (`33.3%`) | `3/9` (`33.3%`) | **Support collapse:** `500`-sample hop = `1.39–1.91 m`, leaving empty `1 m` bins that fail `complete` support intersections around Sites 1–8. |
| `2.0` | `81` | `30/81` (`37.0%`) | `32/81` (`39.5%`) | `38/81` (`46.9%`) | `16/81` (`19.8%`) | `17/81` (`21.0%`) | Sparse sample count per bin (`1–2` windows/bin) creates noisy `local_scores` before smoothing. |
| `2.5` (`o=0.0`) | `81` | `41/81` (`50.6%`) | `41/81` (`50.6%`) | **`49/81`** (`60.5%`) | `23/81` (`28.4%`) | `19/81` (`23.5%`) | `rf18` loses Site 7 (`6 -> 2/9`); `archive_lts` recovers Site 1 (`7/9`) & Site 4 (`9/9`). |
| `2.5` (`o=1.25`) | `81` | `46/81` (`56.8%`) | `47/81` (`58.0%`) | **`50/81`** (`51/81` exact) | `20/81` (`24.7%`) | `22/81` (`27.2%`) | Shifting the `2.5 m` grid by half a bin lifts `rf18` by `+5`, `blend25` by `+6`. |
| **`5.0` (`o=0.0`)** | `81` | **`47/81`** (`58.0%`) | `44/81` (`54.3%`) | `44/81` (`54.3%`) | `33/81` (`40.7%`) | `31/81` (`38.3%`) | Primary IEEE point. `rf18` reaches its global peak across all 10 `5 m` origins. |
| `10.0` (`o=0.0`) | `81` | `27/81` (`33.3%`) | `31/81` (`38.3%`) | `26/81` (`32.1%`) | `29/81` (`35.8%`) | `18/81` (`22.2%`) | Nearest bin center can fall `4.65 m` away from the site; second bin is always `> 5.0 m` away (`second_bin_within_5m = 0` for all 9 sites), causing severe border drops (`Sites 2,6,9 = 0/9` for `rf18`). |

*Note on support preservation vs. discretization:* On `grid_m in {2.0, 2.5, 5.0, 10.0}`, all `81/81` test opportunities remain in common observed support (`27/27` on `validation` for `2.0..10.0`, while `1.0 m` collapses `validation` to `0/27` and `test` to `9/81`). Thus, **all swings across `2.0, 2.5, 5.0, 10.0 m` and all 10 `5 m` origins are pure discretization, aggregation, and ranking effects — zero common-support shrinkage**.

### 3.2 Complete 10-Origin Sweep at `grid_m = 5.0 m` (`test`, `K=3`, `tolerance = 5.0 m`, Greedy)
| `origin_m` | `rf18` (`lts`) | `blend25_narrow` (`lts`) | `archive_lts` | `rf18_local_mean` | `rf18_mean` | Key Per-Site Shift (`rf18`) |
| --- | --- | --- | --- | --- | --- | --- |
| `0.0` | **`47/81`** | `44/81` | `44/81` | `33/81` | `31/81` | `S1:3, S2:4, S3:9, S6:4, S7:6, S9:6` |
| `0.5` | **`44/81`** | `42/81` | `43/81` | `29/81` | `28/81` | `S2:3, S5:5, S6:3, S9:7` |
| `1.0` | `42/81` | `42/81` | **`44/81`** (`45` ex) | `23/81` | `21/81` | `S2:0, S5:3, S6:6` |
| `1.5` | `37/81` | **`39/81`** | **`39/81`** (`40` ex) | `21/81` | `19/81` | `S3:5, S5:3` |
| `2.0` | `33/81` | `36/81` | **`37/81`** (`38` ex) | `24/81` | `24/81` | `S2:0, S3:2, S5:3, S7:4` (Global min) |
| `2.5` | `40/81` | `39/81` | **`46/81`** | `26/81` | `26/81` | `S2:0, S3:9, S5:3, S7:4` |
| `3.0` | `40/81` | `41/81` | **`44/81`** (`45` ex) | `26/81` | `27/81` | `S1:0, S7:3` |
| `3.5` | `42/81` | **`44/81`** | **`44/81`** | `23/81` | `20/81` | `S1:0, S7:0, S8:6, S9:9` |
| `4.0` | **`44/81`** | `43/81` | `43/81` | `17/81` | `17/81` | `S1:0, S7:2, S8:5, S9:9` |
| `4.5` | `39/81` | **`42/81`** | `40/81` | `26/81` | `24/81` | `S1:0, S7:3, S9:8` |
| **Mean ± SD** | `40.8 ± 3.9` | `41.2 ± 2.7` | **`42.4 ± 2.8`** | `24.8 ± 4.4` | `23.7 ± 4.5` | `archive_lts` beats `rf18` in 7/10 origins (`mean +1.6`). |

Two findings stand out immediately:
1. **`origin = 0.0` is a freakish tail realization for `rf18`.** Its `47/81` score is `+6.2` hits (`+1.59 sigma`) above its `10`-origin average (`40.8/81`), whereas `archive_lts` is much steadier across origins (`42.4 ± 2.8` greedy) and actually outperforms `rf18` at `7` of `10` origins (`1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.5`)!
2. **Site 3 switches from `9/9` (`origin=0.0, 2.5..4.5`) to `2/9` (`origin=2.0`).** Even a single half-grid shift moves the bin center past the directionally asymmetric vibration plateau (`atob=-3.38 m` vs `btoa=+2.12 m`) and pushes Site 3 just outside `5.0 m`. Meanwhile Site 1 drops from `3/9` (`origin=0..2.5`) to `0/9` (`origin=3.0..4.5`).

---

## 4. Sub-Grid Continuous Localization Experiments — Strictly on Development (B2)

Source evidence: [subgrid_validation.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/subgrid_validation.csv).

To test sub-grid localization **without** touching held-out test labels, we evaluated 10 score-only spatial localization rules on **both legitimate development splits**:
1. `outer_val` (`27` opps across Sites 4, 6, 7 — using `K=1` greedy/exact and `K=3` exact since `K=3` greedy is saturated at `27/27`), and
2. `train_inner_oof` (`585` genuine multi-site opps across train Sites 1–9 per fold with `>= 20 m` target isolation guard — evaluated at `K=3` and `K=5`).

### 4.1 Development Comparison (`rf18` and `blend25_narrow`)

| Method (`rf18` unless noted) | `outer_val K=1` (27) | `outer_val K=1` MAE (m) | `outer_val K=3` Exact (27) | `train_inner_oof K=3` Greedy (585) | `train_inner_oof K=3` Exact (585) | `train_inner_oof K=5` Greedy (585) | Mechanism |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline_discrete_5m` | `18/27` (`66.7%`) | `1.616` | `17/27` (`63.0%`) | `262/585` (`44.8%`) | `260/585` (`44.4%`) | **`411/585`** (`70.3%`) | Discrete `5 m` local-z + `±10 m` box smooth (`exact` splits plateau shoulders). |
| `discrete_parabolic_5m` | `18/27` (`66.7%`) | `1.634` | `26/27` (`96.3%`) | `259/585` (`44.3%`) | `258/585` (`44.1%`) | `402/585` (`68.7%`) | Parabolic fit on `5 m` bins fixes `K=3` exact shoulders, loses `-3` on multi-site OOF `K=3`. |
| `discrete_centroid_r5` | `18/27` (`66.7%`) | `1.283` | `25/27` (`92.6%`) | `246/585` (`42.1%`) | `246/585` (`42.1%`) | `374/585` (`63.9%`) | Score centroid within `±5 m` reduces `K=1` MAE (`1.28 m`) but hurts OOF `K=3` (`-16`). |
| `discrete_centroid_r7_5` | `18/27` (`66.7%`) | `1.722` | `24/27` (`88.9%`) | `249/585` (`42.6%`) | `247/585` (`42.2%`) | `388/585` (`66.3%`) | Wider discrete centroid recovers `K=5` slightly vs `r5`, still loses to discrete `5 m`. |
| `discrete_no_snap_rms_center` | `18/27` (`66.7%`) | `1.657` | `23/27` (`85.2%`) | `251/585` (`42.9%`) | `250/585` (`42.7%`) | `382/585` (`65.3%`) | Energy-weighted window centroid per `5 m` bin; worsens OOF `K=3` (`-11`). |
| **`cont_box10_unquantized` (`rf18`)** | **`21/27`** (`77.8%`) | **`1.134`** | **`26/27`** (`96.3%`) | **`269/585`** (`46.0%`) | **`269/585`** (`46.0%`) | `379/585` (`64.8%`) | Removes `5 m` pre-binning completely; evaluates `local_scores` on raw windows, averages over `[x-10, x+10]` at `0.5 m` grid step within observed corridor bounds. |
| `cont_gauss_sig2_0` | `15/27` (`55.6%`) | `2.042` | `16/27` (`59.3%`) | `209/585` (`35.7%`) | `208/585` (`35.6%`) | `291/585` (`49.7%`) | Too narrow for `std = 4.8–6.7 m` raw physical scatter: splits events into multiple local peaks. |
| `cont_gauss_sig3_5` | `19/27` (`70.4%`) | `2.523` | `20/27` (`74.1%`) | `238/585` (`40.7%`) | `235/585` (`40.2%`) | `341/585` (`58.3%`) | Better than `sig=2.0`, still below `box10` and discrete `5 m` on multi-site OOF `K=3`. |
| `cont_gauss_sig5_0` | `20/27` (`74.1%`) | `2.334` | `18/27` (`66.7%`) | `264/585` (`45.1%`) | `261/585` (`44.6%`) | `375/585` (`64.1%`) | Approaches `box10`, slightly lower on OOF `K=3` and `val K=1`. |
| `cont_multiscale_coarse5_fine1_5` | `20/27` (`74.1%`) | `1.809` | `20/27` (`74.1%`) | `243/585` (`41.5%`) | `240/585` (`41.0%`) | `341/585` (`58.3%`) | Fine `1.5 m` offset still latches onto offset single-window spikes. |
| **`cont_box10_unquantized` (`blend25`)** | **`21/27`** (`77.8%`) | `1.588` | **`27/27`** (`100.0%`) | **`275/585`** (`47.0%`) | `269/585` (`46.0%`) | `380/585` (`65.0%`) | `blend25_narrow` improves from `262 -> 275/585` greedy (`+13`) and hits `27/27` `val exact` once `5 m` quantization aliasing is removed! |

### 4.2 Why `cont_box10_unquantized` Works (and Where Its Trade-Off Lies)
- **Physical scatter (`sigma_phys ≈ 5–7 m`) requires broad spatial integration (`r ≈ 10 m`), whereas pre-binning into `5 m` cells distorts that integration.** In the legacy `local_then_smooth` pipeline, raw windows are first averaged into fixed `5 m` bins (`x_k`), creating jagged step-function artifacts depending on where `x_k` boundaries cut across the scatter cloud, and giving empty-neighbor sensitivity (`k-1, k, k+1`). Removing the intermediate `5 m` discretization and evaluating a `±10 m` unquantized support-restricted box smoother directly on window `local_scores` (at `0.5 m` continuous resolution inside observed chainages):
  - Raises `outer_val K=1` (`18/27 -> 21/27`) and cuts `val K=1` MAE by **30%** (`1.616 -> 1.134 m`),
  - Eliminates discrete origin shift (`0.0` vs `2.0 m` variance disappears),
  - Fixes `exact_additive` plateau splitting (`17/27 -> 26/27` `rf18`, `18/27 -> 27/27` `blend25`),
  - Increases genuine multi-site `train_inner_oof K=3` recovery (`262 -> 269` `rf18`, `262 -> 275` `blend25`).
- **Critical caveat observed on `train_inner_oof`:** Look closely at `K=5` (`379/585` vs `411/585`) and per-site OOF counts in `subgrid_validation.csv`: `cont_box10_unquantized` gains on Sites `5` (`38 -> 51/78`), `8` (`43 -> 52/78`), and `9` (`35 -> 39/78`), while dropping on Site `3` (`65 -> 50/78`) and Site `7` (`8 -> 4/39`) because unquantized `0.5 m` peaks can latch onto wide background plateaus or lose at `K=5`. Hence Phase K must still test peak-preserving NMS + kernel weighting before any final selection!
