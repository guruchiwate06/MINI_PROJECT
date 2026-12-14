# Coordinate Uncertainty & Spatial Registration Audit (Phases B3–B4)

## 1. Executive Summary
- **Empirical window-to-target scatter (`std = 4.84–6.74 m`) and systematic travel-direction lag (`up to 5.49 m`) ALREADY rival or exceed the entire `5.0 m` localization tolerance before any grid rounding occurs.**
- **No independent optical survey or pulse-per-second (PPS) hardware timestamp synchronization exists** for Rail-VIVID's `2 kHz` vibration streams and interpolated GNSS log (inherited from the alignment pipeline configuration documented in [READY.json](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_research_replays/model_training/artifacts/railvivid_v1/READY.json), [DATASET_COMPATIBILITY_MATRIX.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/phase2/DATASET_COMPATIBILITY_MATRIX.csv), and [coordinate_uncertainty_empirical.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/coordinate_uncertainty_empirical.csv)).
- Consequently, the `5.0 m` localization tolerance sits **at or below the physical spatial scatter floor** set by run-to-run GNSS alignment spread (`uncertainty_m = 15.0 m`, `max_time_residual_s = 0.1 s` in `READY.json`), the `~2.8–3.8 m` traversal length of a `1000`-sample window, and extended physical excitation across switch/joint structures.

---

## 2. Structural Coordinate Transformation Chain & Sampling Geometry

From raw telemetry lineage ([READY.json](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_research_replays/model_training/artifacts/railvivid_v1/READY.json), [runs.csv](file:///E:/Rail-VIVID_TrackOT_V2/railvivid_v1/runs.csv), [windows.csv](file:///E:/Rail-VIVID_TrackOT_V2/railvivid_v1/windows.csv), and [DATASET_COMPATIBILITY_MATRIX.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/phase2/DATASET_COMPATIBILITY_MATRIX.csv)):
1. **Accelerometer sampling:** `6` vertical vibration channels sampled at **`sampling_hz = 2000 Hz`** (`units: "g"`) across `20` passes (`AtoB` and `BtoA`, target speeds across `20` and `22.5` km/h+ runs visible in `runs.csv`, `~230–297 s` per run). Notice DR-Train uses nominal `1.6 kHz`, whereas Rail-VIVID's prepared arrays use `2 kHz`.
2. **Sliding window segmentation:** Fixed **`window_samples = 1000` (`0.50 s` duration)** with **`stride_samples = 500` (`0.25 s` hop)**; at `5.56–7.64 m/s`, each window spans **`~2.8–3.8 m`** of rail with a **`~1.4–1.9 m`** hop between adjacent window centers, and **`positive_radius_m = 6.0 m`** / **`buffer_radius_m = 18.0 m`** around reference sites (`max_reference_distance_m = 5.0 m`).
3. **GNSS midpoint interpolation:** Each window is timestamped at its midpoint (`timestamp_ns`) and mapped to interpolated GNSS chainage (`chainage_m`) referenced to `reference_run = AtoB_20_1` (`AtoB` / `BtoA` corridor conventions).
4. **Directional alignment asymmetry:** Any fixed hardware time latency `dt` between vibration impact arrival (or bogie-sensor longitudinal offset along the car) and the GNSS fix shifts inferred `chainage_m` by **`+v * dt` in `AtoB`** and **`-v * dt` in `BtoA`**, yielding a net directional separation **`Delta_dir ≈ 2 * v * dt`**, compounded by the `0.50 s` (`~3 m`) discrete window boxcar integration and spatial spline smoothing!

Wait — notice how critical that distinction is (`2000 Hz` / `1000` samples = `0.50 s` vs GNSS jitter): an empirically observed raw RMS peak scatter of **`std = 4.84–6.74 m`** across traversals and site-specific offsets up to **`4.54 m`** (and `AtoB - BtoA` shifts of **`-5.49 m` to `+3.03 m`**) CANNOT be explained solely by the `~3 m` window width (`half-width ~1.5–1.9 m`); it proves genuine multi-meter traversal registration variance and/or physical excitation spread across multi-sleeper turnout/joint zones!

---

## 3. Empirical Physical Peak Scatter & Directional Asymmetry Across All 9 Sites (B3)

Source evidence: [coordinate_uncertainty_empirical.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/coordinate_uncertainty_empirical.csv).

Using raw window RMS energy inside `±15 m` around each documented site (`16–19` traversals per site across `AtoB` and `BtoA`, using **raw signal energy completely independent of any trained detector**):

| Site ID | Feature Type | Traversals (`n_runs`) | Reference Lateral Dist (m) | Mean Peak Error (m) | Run-to-Run Std (m) | `AtoB` Mean Err (m) | `BtoA` Mean Err (m) | Directional Gap `AtoB - BtoA` (m) | Mean Peak Kurtosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1** | Joints | 16 | `0.819` | `-0.290` | **`6.740`** | `+1.605` | `-1.427` | **`+3.032`** | `10.03` |
| **2** | Joints | 16 | `0.322` | **`+3.428`** | `5.251` | `+3.701` | `+3.263` | `+0.438` | `9.03` |
| **3** | Joints | 16 | `0.272` | `+0.058` | `6.162` | `-3.376` | `+2.119` | **`-5.494`** | `8.68` |
| **4** | Divergence | 19 | `0.250` | `-0.851` | `6.061` | `-2.084` | `-0.131` | `-1.953` | `8.62` |
| **5** | Convergence | 16 | `0.758` | `+2.080` | `4.919` | `+1.424` | `+2.475` | `-1.051` | `9.15` |
| **6** | Joints | 19 | `0.260` | **`+3.168`** | `6.131` | `+4.319` | `+2.496` | `+1.823` | `9.37` |
| **7** | Joints | 19 | `0.459` | `-0.706` | `5.100` | `-1.308` | `-0.354` | `-0.954` | `8.86` |
| **8** | Joints | 16 | `0.603` | `+0.755` | `6.351` | `+2.213` | `-0.120` | **`+2.333`** | `10.98` |
| **9** | Joints | 16 | `0.097` | **`-4.536`** | `4.837` | **`-7.070`** | **`-3.015`** | **`-4.056`** | **`17.57`** |

### Key Diagnostic Observations
1. **Static site-specific coordinate offsets up to `4.54 m`:** Sites `2` (`+3.43 m`), `6` (`+3.17 m`), `5` (`+2.08 m`), and `9` (`-4.54 m`) exhibit large non-zero mean offsets between the documented GPS reference point and the peak raw acceleration RMS window! Notice Site `9` (`-4.54 m`, `-7.07 m` in `AtoB`) has the **strongest raw kurtosis (`17.57`)** in the corridor, yet its `AtoB` energy peak lies more than `2 m` beyond the `5.0 m` evaluation gate! This happens because a GPS-inventoried joint marker sits at one end of a switch/insulated-joint or multi-sleeper disturbed zone while bogie/body impulse excitation peaks before/after the marker.
2. **Opposite-sign directional shifts (`-5.49 m` vs `+3.03 m`):** Notice `AtoB - BtoA` is **negative** on Site 3 (`-5.49 m`), Site 9 (`-4.06 m`), Site 4 (`-1.95 m`), Site 5 (`-1.05 m`), and Site 7 (`-0.95 m`), and **positive** on Site 1 (`+3.03 m`), Site 8 (`+2.33 m`), Site 6 (`+1.82 m`), and Site 2 (`+0.44 m`). Because the sign reverses between sites along the same runs, the cause is **NOT** a single uniform scalar GPS clock delay (`const * v`) — rather, it reflects **combined `1000`-sample window edge excitation (`~3 m`), asymmetric rail-joint/turnout entry vs. exit geometry, and run-by-run GNSS interpolation noise**.
3. **Why `discrete_5m` works only with `±10 m` smoothing:** A raw physical peak scatter of `std = 4.8–6.7 m` means individual traversals frequently miss a narrow kernel (`sigma = 2.0–3.5 m`, `cont_gauss_sig2_0` scores only `16/27` on `outer_val K=3` vs `26/27` for `box10`), whereas averaging over `±10 m` pools energy back toward the true mode across multiple sleepers!

---

## 4. Hypothetical Perturbation Budget Experiments (Explicitly Synthetic) (B3)

Because ground-truth millisecond timing calibration is absent, we conducted explicitly synthetic coordinate-perturbation stress tests ([coordinate_uncertainty_perturbations.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/coordinate_uncertainty_perturbations.csv)) using `rf18` (`discrete_5m_local_then_smooth` vs. narrow continuous `continuous_gauss_3_5m`), perturbing evaluation window coordinates via zero-mean Gaussian run jitter (`15` Monte Carlo trials per `sigma`) and constant directional bias `±b`:

### 4.1 Gaussian Run-Level Coordinate Jitter (`sigma = 0..5.0 m`, `15` MC Trials)
| `sigma_m` | `val K=1` Discrete (`5m_lts`) | `val K=1` Cont Gauss `3.5m` | `test K=3` Discrete (`5m_lts`) | `test K=3` Cont Gauss `3.5m` |
| --- | --- | --- | --- | --- |
| `0.0 m` | `18.0/27` (`66.7%`) | **`19.0/27`** (`70.4%`) | `47.0/81` (`58.0%`) | `31.0/81` (`38.3%`) |
| `0.5 m` | `18.5/27` (`68.6%`) | **`19.0/27`** (`70.4%`) | `45.3/81` (`55.9%`) | `31.7/81` (`39.2%`) |
| `1.0 m` | **`19.6/27`** (`72.6%`) | `18.5/27` (`68.6%`) | `43.3/81` (`53.4%`) | `32.7/81` (`40.3%`) |
| `2.0 m` | **`18.8/27`** (`69.6%`) | `17.3/27` (`64.2%`) | `37.7/81` (`46.5%`) | `30.5/81` (`37.7%`) |
| `3.0 m` | **`16.1/27`** (`59.8%`) | `14.7/27` (`54.3%`) | `34.2/81` (`42.2%`) | `28.4/81` (`35.1%`) |
| `5.0 m` | `12.9/27` (`47.7%`) | `12.4/27` (`45.9%`) | `27.3/81` (`33.7%`) | `24.1/81` (`29.7%`) |

### 4.2 Systematic Directional Offset Bias (`±1.0 m`, `±2.0 m`)
| Bias (`AtoB +b`, `BtoA -b`) | `val K=1` Discrete | `test K=3` Discrete | `test K=3` Cont Gauss `3.5m` |
| --- | --- | --- | --- |
| `-2.0 m` | `20.0/27` (`74.1%`) | `39.0/81` (`48.1%`) | `31.0/81` |
| `-1.0 m` | **`22.0/27`** (`81.5%`) | **`47.0/81`** (`58.0%`) | `34.0/81` |
| `0.0 m` | `18.0/27` (`66.7%`) | **`47.0/81`** (`58.0%`) | `31.0/81` |
| `+1.0 m` | `19.0/27` (`70.4%`) | `41.0/81` (`50.6%`) | `34.0/81` |
| `+2.0 m` | `18.0/27` (`66.7%`) | `33.0/81` (`40.7%`) | `29.0/81` |

---

## 5. Localization Error Budget Summary (B4)

| Error Source | Verified Magnitude / Bound | Evidence Classification |
| --- | --- | --- |
| **Algorithmic `5 m` Grid Origin Phase Aliasing** | **`33/81` to `47/81`** (`14/81` range; mean `40.8/81`; drops `10+` sites partially/completely on origin rotation). | **Demonstrated Algorithmic Artifact** ([grid_aliasing.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/grid_aliasing.csv)) |
| **Physical Raw Energy Scatter (`run-to-run`)** | **`std = 4.84–6.74 m`** across all 9 sites; `sigma = 2 m` synthetic jitter alone drops `47 -> 37.7/81`. | **Demonstrated Physical / Registration Variance** ([coordinate_uncertainty_empirical.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/coordinate_uncertainty_empirical.csv)) |
| **Site Static Mean Offset vs. Documented Chainage** | Up to **`-4.54 m`** (Site 9) and **`+3.43 m`** (Site 2); `-1.0 m` directional shift boosts `val K=1` from `18 -> 22/27` without changing any model! | **Demonstrated Registration Mismatch** |
| **Directional `AtoB - BtoA` Shift** | **`-5.49 m` to `+3.03 m`** (site-dependent sign: structural turnout entry/exit + finite window asymmetry + GPS lag). | **Demonstrated Empirical Directional Offset** |
| **Absolute GNSS Timing Synchronization (`ms` precision)** | Unknown (`max_time_residual_s = 0.1 s` nominal alignment in `READY.json`, without optical survey markers); exact sub-meter physical offset cannot be separated from turnout/joint excitation extent. | **Uncertain / Blocked by Missing Telemetry** |

### Precision vs. Accuracy Distinction
Increasing grid precision below `5 m` (e.g. `0.5 m` continuous peaks) improves **algorithmic repeatability** across grid origins **ONLY IF paired with `~10 m` spatial averaging**. Claiming sub-meter physical track-coordinate *accuracy* relative to true physical defects is unwarranted given the `4.8–6.7 m` run-to-run peak scatter and `-4.5 to +3.4 m` systematic offsets relative to the GPS site pin.
