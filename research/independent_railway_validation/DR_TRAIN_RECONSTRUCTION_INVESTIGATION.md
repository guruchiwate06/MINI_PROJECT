# DR-Train Reconstruction & External Validation Feasibility Investigation (Phase D)

## 1. Objective

Re-evaluate whether the canonical DR-Train dataset (`Zenodo 5816232`, Pittsburgh Light Rail `LRV4306` & `LRV4313`) contains recoverable physical supervision, timebase synchronization, or route linkage beyond what Phases II–IV established, or whether it must remain **Tier C (unsupervised stability & label-audit only)**.

## 2. Verified Archive & Cohort Inventory (Reconciled From Phase II–IV Outputs)

- **Canonical Rebuilt Archive (`data_files.rebuilt.zip`):** `138,788,359,897` bytes, MD5 `4162d8050b97c3b0a9618676d87e2e6e` verified matching publisher record `https://zenodo.org/records/5816232`. (Original corrupt `data_files.zip` had `md5: 18e6642d2e30e8d73406a409e105a65e` due to a 1.87 MB corruption at bytes `89,445,466,628..89,447,334,404`, and has now been safely removed after full verification of `data_files.rebuilt.zip`).
- **Sensor Fleet & Retained Clean Cohort:**
  - `LRV4306`: `30,094` accelerometer `.mat` files (`5` channels each; channel `1` has `6,018` files, channels `2–5` have `6,019`), `6,019` GPS `.mat` files.
  - `LRV4313`: `11,648` accelerometer `.mat` files (`8` channels × `1,456`), `1,456` GPS `.mat` files.
  - Quality-controlled eligible traversals: **`6,240`** (`78` structural exclusions, `555` layout/other exclusions -> `6,873` candidates; `6318` run through numeric QC). After removing `35` exact/duplicate pairs (`70` implicated traversals), **`6,170`** duplicate-excluded traversals remain.

## 3. Specific Blocking Gaps Diagnosed

| Verification Axis | Verified State in Publisher Release & Phase II–IV Audits | Reconstruction Feasibility Verdict |
|---|---|---|
| **Maintenace Log Semantics** (`track_logs.csv`, SHA-256 `78456483...`) | `298` source rows -> `180` trimmed unique schedule rows (`179` case-folded, `75` location strings): **zero completion status, zero asset ID, zero rail side, zero numeric chainage**. Weekly advance notice sheets only (`47` ambiguous, `133` unverifiable; `10` nonspecific, `5` incomplete clock fields, `4` multi-track conflicts, `2` tentative, `1` postponed). | **UNRECONSTRUCTIBLE (`0` confirmed executed work events, `0` eligible negative windows).** Absence of notice does not prove track is defect-free. |
| **Missing Region 4 Geometry Layout** (`ground_truth_rail_layout_GPS/`) | `14` directional CSVs cover Regions `1, 2, 3, 5, 6, 7, 8` inbound/outbound (`~1 m` distance units). **Region 4 (Beechview, containing the independently documented 2016 Beechview project) directional layout CSVs are missing.** (`593` eligible Region 4 passes lack directional geometry.) | **HARD BLOCKER** for corridor-wide Region 4 station/chainage reconstruction; OSM/GTFS only localize coarse stations (`~100 m`), insufficient for `5 m` localized defect matching. |
| **Timebase, `acc_samp`, and Waveform-to-GPS Sync** (`obj_dict.mat`) | `gps_data` exports serial seconds relative to start (`p05=12.6s`, `p50=197.0s`, `p95=600.5s`); `35` duplicate-pair runs showed **`0` matching calendar dates** across UTC and Pittsburgh timezones (`duplicate_recorded_dates.json`). `obj_dict.mat` uses MATLAB MCOS pass objects opaque to SciPy/Octave without licensed MATLAB class definitions, leaving exact `acc_samp` / cross-vehicle `LRV4306` (`5` ch) vs `LRV4313` (`8` ch) sync unverified at `<5 m` precision. | **HARD BLOCKER** for supervised `<5 m` defect registration. |

## 4. Final Phase D Disposition for DR-Train

- **Tier Assignment:** **Tier C — Unsupervised Cross-Day Stability & Label-Auditing Evidence Only.**
- **What DR-Train validly contributes to the IEEE paper:**
  1. **Label-audit warning (`180` schedule notices -> `0` confirmed executed events):** Quantifies why operator schedule logs cannot be naively treated as physical ground truth without completion/chainage verification (`beechview_coverage`, `schedule_register`).
  2. **Duplicate & Partition Leakage Quantification (`duplicate_leakage.json`):** Demonstrates on `6,240` traversals (`6,170` clean) that unsupervised robust amplitude (`Spearman = 0.99996`, top-decile overlap `1.000`) and spectral stability (`Spearman = 0.99988`, top-decile overlap `1.000`) remain invariant under leakage cleanup across `500` random partition draws, whereas Isolation Forest shifts (`Spearman = 0.9692`).
- **What DR-Train CANNOT support:** Supervised physical defect localization benchmarking (`5 m` tolerance, `K=3` referrals) against independent ground truth.
