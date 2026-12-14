# Site-Level Physical Error Taxonomy (Phase C)

## 1. Overview Across All 9 Documented Physical Sites

Source evidence: [site_error_taxonomy.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/site_error_taxonomy.csv) and [coordinate_uncertainty_empirical.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/coordinate_uncertainty_empirical.csv).

Every site has **`9` primary held-out opportunities** (`3` test traversals × `3` random seeds = `9`, totaling `81` across all `9` sites on the `5 m, origin = 0.0, 1 pass, K=3, tol = 5.0 m` primary benchmark). No single failure mechanism explains all `34` missed opportunities of `rf18` (`47/81` recovered): **budget competition (`15/34`), `±10 m` box smoothing suppression (`10/34`), `20 m` spacing exclusion by nearby clutter peaks (`5/34`), grid/plateau misalignment (`3/34`), and weak raw/model score (`1/34`)** all contribute substantially, and individual sites switch roles depending on spatial smoothing and fusion.

| Site ID | Fold | Feature (`Size`) | Chainage (m) | Raw RMS Ratio / Max Kurt | `5m` Grid Err (m) | `rf18 lts` | `blend25 lts` | `tcn_narrow lts` | `archive lts` | `rf18 stl` | `rf18 tol=10m` | Primary Failure Mode (`rf18`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1** | 1 | Joints (`2.0 cm`) | `177.27` | `1.113` / `8.47` | `0.235` | `3/9` | `2/9` | `3/9` | `5/9` | `3/9` | `3/9` | `excluded_by_spacing` (`4`), `budget_comp` (`2`), `fusion` (`1`) |
| **2** | 1 | Joints (`2.0 cm`) | `295.23` | `1.199` / `7.09` | **`2.270`** | `4/9` | `3/9` | `0/9` | `0/9` | `3/9` | `4/9` | `wrong_candidate_grid_or_plateau` (`2`), `budget_comp` (`2`), `poor_score` (`1`) |
| **3** | 1 | Joints (`2.4 cm`) | `349.65` | `1.195` / `5.84` | `2.147` | **`9/9`** | **`9/9`** | `8/9` | **`9/9`** | **`9/9`** | **`9/9`** | `all_recovered` (`9/9`; median beating segs = `0.0`) |
| **4** | 2 | Divergence | `441.01` | `1.201` / `6.11` | `1.492` | `5/9` | `5/9` | `1/9` | `6/9` | `0/9` | `5/9` | `suppressed_by_smoothing` (`3`), `wrong_grid_or_plateau` (`1`) |
| **5** | 2 | Convergence | `556.17` | `1.125` / `8.25` | `1.335` | `7/9` | `6/9` | `6/9` | `8/9` | `6/9` | `7/9` | `lost_workload_budget_competition` (`2`), `fusion` (`1`) |
| **6** | 2 | Joints (`2.0 cm`) | `702.32` | `1.092` / `5.37` | `0.184` | `4/9` | `4/9` | `6/9` | `2/9` | **`9/9`** | `4/9` | `suppressed_by_smoothing` (`5`; raw `0.772` & `stl 9/9`!) |
| **7** | 3 | Joints (`2.5 cm`) | `1177.72` | `1.157` / `5.91` | `0.218` | `6/9` | `6/9` | `3/9` | `1/9` | **`0/9`** | `6/9` | `lost_workload_budget_competition` (`3`; `stl 0/9 -> lts 6/9`) |
| **8** | 3 | Joints (`2.3 cm`) | `1307.38` | `1.091` / `4.13` | `0.116` | `3/9` | `1/9` | `0/9` | `4/9` | `4/9` | `3/9` | `lost_workload_budget_competition` (`6`), `fusion` (`2`) |
| **9** | 3 | Joints (`3.0 cm`) | `1429.51` | **`1.193`** / **`9.68`** | `2.010` | `6/9` | **`8/9`** | `7/9` | **`9/9`** | `6/9` | `7/9` | `suppressed_by_smoothing` (`2`), `spacing` (`1`); rescued `+2` by TCN! |

*(Column key: `lts` = `local_then_smooth`, `stl` = `smooth_then_local`, `median_segs_beating` in `site_error_taxonomy.csv` counts candidate segments beating the best within-5m bin under `rf18 lts`.)*

---

## 2. Quantitative Failure Breakdown of the `34` Missed Opportunities (`rf18 lts`, `47/81`)

Aggregating the audited deterministic categories in [site_error_taxonomy.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/site_error_taxonomy.csv) across `34` misses (`+3` net / `5` destroyed vs `3` gained on `blend25_narrow`):

| Audited Failure Category | `rf18 lts` Misses (`n = 34`) | Share of `34` Misses | Affected Sites (`miss count`) | Audit Criteria |
| --- | --- | --- | --- | --- |
| **`lost_workload_budget_competition`** | **`15`** | **`44.1%`** | `Site 8 (6), Site 7 (3), Site 1 (2), Site 2 (2), Site 5 (2)` | Within-5m candidate score `>= 0` (strong local peak exists, not blocked within `20 m`), yet `> 3` distant track clutter peaks elsewhere on the `~1.5 km` corridor outscore it (`median_segs_beating = 5..13`). |
| **`suppressed_by_smoothing`** | **`10`** | **`29.4%`** | `Site 6 (5), Site 4 (3), Site 9 (2)` | Strong raw/local signal (`mean_raw_within5` or `mean_local_within5` higher than `smooth_within5`, or `smooth_then_local` outperforms `local_then_smooth`), yet `±10 m` box averaging dilutes the peak or pulls an adjacent bin out of `5 m`. |
| **`excluded_by_spacing`** | **`5`** | **`14.7%`** | `Site 1 (4), Site 9 (1)` | Another candidate within `(5 m, 20 m]` beats the within-5m candidate and triggers `20 m` NMS suppression, blocking any visit inside `±5 m` (directly verifiable in `Oracle Stage 3 Top-5 Peaks` when relaxing clutter/NMS). |
| **`wrong_candidate_grid_or_plateau`** | **`3`** | **`8.8%`** | `Site 2 (2), Site 4 (1)` | Raw/local response peaks off-bin (`Site 2: +3.43 m` physical scatter; `5 m@0` grid error `2.27 m` straddling boundary) or creates a broad shoulder selected outside `5.0 m`. |
| **`useful_response_poor_score`** | **`1`** | **`2.9%`** | `Site 2 (1)` | Vibration impulse present (`mean_raw_rms_ratio = 1.199`, `max kurt = 7.09`), yet `mean_local_within5` fails to clear background noise. |
| **Total `rf18` Misses (`81 - 47`)** | **`34`** | **`100.0%`** | `8` of `9` sites (`Site 3 = 0` misses) | Zero sites fall in `no_discriminative_vibration_response` (`mean_raw_rms_ratio` `1.091–1.201`, `raw kurt` `4.13–9.68` across all `9` sites). |

*(Additional secondary mechanism on fusion: **`suppressed_by_fusion`** destroys **`5`** `rf18` hits — `Site 1 (1), Site 2 (1), Site 5 (1), Site 8 (2)` — while TCN fusion rescues **`+3`** (`Site 9: +2` net with `1` inversion / `3` rescues) in `blend25_narrow`, giving `44/81`.)*

---

## 3. Site-by-Site Mechanistic Profiles (Folders 1–3)

### Fold 1 Test Sites (Sites 1, 2, 3)
- **Site 1 (`177.27 m`, Joints `2.0 cm`):** Strongest failure case of **nearby flanking clutter (`excluded_by_spacing: 4`)** plus two budget losses (`median_segs_beating = 9`). Its raw score within `5 m` (`0.4481`) drops after local contrast (`0.3354`) and smoothing (`0.2984`). Notice `origin = 3.0..4.5` collapses Site 1 from `3/9` to **`0/9`**, whereas `archive_lts` gets `5/9` (`7/9` at `2.5 m`) — Site 1 lies right next to a flanking vibration ridge within `6–20 m`.
- **Site 2 (`295.23 m`, Joints `2.0 cm`):** Classic **static coordinate offset (`+3.43 m` downstream) + grid boundary (`2.270 m` bin center error at `origin=0.0`)**. Notice `archive_lts` scores **`0/9`** (`rf66/TCN` misses Site 2 across almost all discrete origins), whereas `rf18 lts` recovers `4/9` at `origin=0.0` (where bin center `292.5 m` vs `297.5 m` still catches the `+3.43 m` shoulder) — **yet drops to `0/9` at `origin=1.0..2.5`** when the shifted bin excludes the peak (`mean_local = 0.341 -> mean_smooth = 0.287`). Notice `rf18 cont_gauss_3.5m` improves Site 2 (`4 -> 5/9`).
- **Site 3 (`349.65 m`, Joints `2.4 cm`):** **The single universally easy corridor anchor (`9/9` across `rf18`, `blend25`, `archive_lts`, `stl`)** because `median_segs_beating = 0.0`. Yet even Site 3 has a **`-5.494 m` directional asymmetry** (`atob=-3.38 m` vs `btoa=+2.12 m`) that makes it drop to `2/9` at `5 m, origin=2.0`!

### Fold 2 Test Sites (Sites 4, 5, 6)
- **Site 4 (`441.01 m`, Divergence):** Smooth turnout transition zone where `local_scores` (`mean = 0.675`) beats `smooth_then_local` (`0/9`, completely suppressed when global segment smoothing washes out local z-score!), while `rf18 lts` recovers `5/9` (`cont_gauss_3.5m` reaches `7/9`, proving narrower continuous localization helps wide turnouts!).
- **Site 5 (`556.17 m`, Convergence):** High raw RMS (`1.125`) and kurtosis (`8.25`), cleanly isolated (`median_segs_beating = 2.0`), achieving `7/9` under `rf18 lts` (`8/9` under `archive_lts`). Its only two `rf18` misses come from corridor-wide budget competition (`K=3`), plus `1` fusion loss (`6/9` under `blend25`).
- **Site 6 (`702.32 m`, Joints `2.0 cm`):** **Severe smoothing inversion.** Site 6 has the **highest raw within-5m `rf18` probability (`0.7723`) and local contrast (`0.7093`) of all 9 sites**, yielding **`9/9` under `rf18_smooth_then_local` (`stl`) and `6/9` under `rf18_local_mean`/`rf18_mean`** — yet **`±10 m` box smoothing collapses it to `4/9`** (`mean_smooth = 0.565`, `archive_lts = 2/9`) because Site 6 sits in a quiet local neighborhood that dilutes an isolated narrow spike when averaged across `25 m` (`5` neighboring `5 m` bins)!

### Fold 3 Test Sites (Sites 7, 8, 9)
- **Site 7 (`1177.72 m`, Joints `2.5 cm`):** **Exact mirror image of Site 6.** Site 7 hits **`0/9` under `rf18_stl`** (`raw = 0.543`, `local = 0.515`, diluted `mean_smooth = 0.348`), yet **`local_then_smooth` (`rf18 lts` and `blend25 lts`) recovers `6/9`**! Smoothing *before* local z-score destroys Site 7; smoothing *after* local z-score pools multi-sleeper contrast into a `K=3` top-3 win! Remaining `3` misses are budget competition (`median_segs_beating = 5.0`).
- **Site 8 (`1307.38 m`, Joints `2.3 cm`):** Weakest kurtosis contrast (`max kurt = 4.13`, `raw = 0.438`, `mean_local = 0.407`, `median_segs_beating = 13.0`!). Recovered only `3/9` by `rf18`, **`1/9` by `blend25_narrow` (`-2` destroyed)**, and `0/9` by `tcn_narrow`.
- **Site 9 (`1429.51 m`, Joints `3.0 cm`):** Largest documented-point energy offset (`-4.536 m` overall, `-7.070 m` in `AtoB`) despite having the **highest raw impact kurtosis (`17.57`)** in the dataset! Because its excitation shifts `-7 m` in `AtoB`, enlarging `tolerance_m` from `5 -> 10 m` gains `+1` (`6 -> 7/9`), and adding the temporal TCN (`blend25_narrow` `6 -> 8/9`, `archive_lts` `9/9`) **rescues Site 9** (`+2` net; `tcn within5 = 0.291`). Crucially, Site 9's `+3/-1` rescue pattern is the **ONLY** site where repaired TCN helps `blend25_narrow`, while hurting `Sites 1, 2, 5, 8`.
