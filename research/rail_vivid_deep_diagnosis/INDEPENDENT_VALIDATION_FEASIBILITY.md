# Independent validation feasibility

Can a model improvement discovered on Rail-VIVID (`9` physical sites, `1.4 km`, single heritage/tourist corridor) be genuinely verified against independent external ground truth today? **Current status: BLOCKED for Category A/B fixed-workload point-site evaluation without new operator/research data exchange.**

## 1. Admission gate requirements (from `EXTERNAL_VALIDATION_REPORT.md`)

To execute the fixed-workload protocol (`N` traversals, `K` constrained referrals per km, inclusive spatial tolerance `tolerance_m`, audited negative support) cleanly on an external dataset, a candidate must satisfy:
1. High-rate onboard accelerometer measurements (`>= 400–2000 Hz`) with mount/channel metadata.
2. Continuous metric track chainage/GPS across **multiple repeated traversals** of the same corridor.
3. An **independently surveyed physical target inventory** (exact point/interval coordinates, defect/fixture type, survey dates).
4. **Complete audited negative support intervals** so an unmatched top-`K` referral inside surveyed track can be verified as a true false alarm rather than an uncatalogued defect.

## 2. Empirical verdict on already-audited DR-Train archive (`Zenodo 5816232`)

Earlier Phase II–IV forensic verification on this workstation (`E:/DR_Train_Canonical/recovery_20261209/data_files.rebuilt.zip`, exact Zenodo MD5 `4162d8050b97c3b0a9618676d87e2e6e`, `138,788,359,897` bytes) established that **DR-Train cannot serve as an independent Category B point-site or maintenance-outcome validation set**:

- **Numeric & GPS cohort ([beechview_coverage.json](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/phase3/evidence/beechview_coverage.json)):** Out of `6,873` traversal keys (`6,318` unambiguous multi-channel+GPS sets), `6,240` passed numeric QC (`78` review, `555` structural exclusions), spanning nominal dates `2013-11-21` to `2016-05-19`. Crucially, `after_reopening = 0` after the Beechview construction project reopened on `2016-09-25`.
- **Maintenance schedule blocker ([schedule_register.json](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/phase3/evidence/schedule_register.json)):** Auditing all `298` raw rows in `track_maintenance_logs/track_logs.csv` yielded `180` distinct seven-field schedule records (`47` ambiguous, `133` unverifiable), **`0` `eligible_completed_work_rows`**, and **`0` `eligible_negative_windows`**, alongside missing track-layout CSVs for `Region 4` (`26` schedule rows).
- **Exact decoded duplicates ([duplicate_verify.json](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/phase4/evidence/duplicate_verify.json), [duplicate_recorded_dates.json](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/phase4/evidence/duplicate_recorded_dates.json), [duplicate_leakage.json](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/phase4/evidence/duplicate_leakage.json)):** `35` LRV4306 traversal pairs across `34` nominally different acquisition dates/groups share bit-for-bit identical 5-channel waveform arrays (`175/175` channels) and identical GPS traces, requiring strict waveform-component blocking (`3,941` train vs `956` test clean) and ruling out naive calendar splits.
- **Outcome:** Category **C / Blocked (`level3_eligible = 0`)**. Usable only for label-free physical characterization, SSL unlabeled pretraining feasibility, and speed/mount drift audits.

## 3. Public & prospective external dataset audit ([DATASET_COMPATIBILITY_MATRIX.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/phase2/DATASET_COMPATIBILITY_MATRIX.csv))

| Dataset | Access & license | Sensors & sample rate | Spatial & repeats | Physical target labels & negative coverage | Verdict & blocker |
| --- | --- | --- | --- | --- | --- |
| **CITEF Corrugation** (`zenodo.16569018`) | Public, `CC BY 4.0` | 2 vertical axle-box channels, `4 kHz` | Doppler chainage; `4` speeds (`40–75 km/h`), `2.448 km` line | `2` severe symptom-selected corrugation intervals only; **flanks unverified**. | **Cat D only.** Negative support intervals incomplete; cannot score top-`K` false alarms. |
| **OnboardEU** (`zenodo.16980643`) | Public, `CC BY 4.0` | Light-rail axle-box acceleration (`1.0.0`) | `25` anonymized location excerpts + speed + relative distance | Selected excerpts around documented irregularities; **warns nearby inventory incomplete**. | **Cat D only.** Anonymous excerpts prevent full-corridor fixed-workload evaluation. |
| **Zorbas Railway Acc.** (`zenodo.13621451`) | Public, `CC BY 4.0` | Stationary wayside XYZ acc., `~91 Hz` (`11 ms`) | No onboard GNSS/chainage; train arrival indices only | Presence detection timestamps, no track defects. | **Cat E.** Wayside fixed point, low rate, wrong sensing geometry. |
| **AIRCAT** (`zenodo.17607068`) | Public, `CC BY 4.0` | Onboard inertial + gyro + env., `40 Hz` | 1 Madrid–Barcelona test run, GPS-tagged | No documented point-site defect inventory. | **Cat E.** `40 Hz` Nyquist (`20 Hz`) misses high-band rail impacts. |
| **ETH Precise Loc.** (`zenodo.7823090`) | Public, `CC BY 4.0` data / MIT code | 2 chassis IMUs + RTK GNSS | 8 Modena–Formigine runs | Position truth only; no defect inventory. | **Cat D (localization).** No defect labels. |
| **Reetz Switch Rig** (`zenodo.10209428`) | Public (`445.6 MB`) | Stationary switch point-machine acc., `25.6 kHz` | Controlled bogie passes on experimental rig | Joints & squats on test rig. | **Cat D (wayside).** Stationary sensor, single switch. |
| **RailAI / VSAA** (`strukton_project` / `ccyppl/VSAA`) | Public code repos (`GitHub`) | ABA + GPS pipeline code | Pipeline scripts only; **raw operator ABA HDF5 files withheld/restricted**. | Proprietary operator inspection data not released. | **Blocked.** Code available, underlying labeled runs confidential. |
| **Iron Ore Line** (`Phusakulkajorn et al. 2025`) | Academic contact required | High-rate axle-box acc. + rail profile + images | In-service corridor runs | Field-inspected squats with optical/profile alignment. | **Highest-priority Cat B candidate** (pending holder transfer, audited negative spans, & repeat runs). |
| **Bragança Freight** (`2026`) / **DLR HavenZuG** | Holder request (future public release planned) | 12 locomotive acc. / axle-box + camera + rail profile | `450 m` case + multi-month logging / HavenZuG repeated runs | Wear, spalling, intact stretches / surveyed rail profiles. | **Prospective Cat A/B** upon holder agreement & full manifest verification. |
| **Brisbane MEMS** / **Dublin–Belfast** | Academic contact required | Onboard MEMS / bogie acc. + TRC track geometry | `10–60 km/h` / `60` passes over `6 km` | Continuous geometry irregularities, not discrete point defects. | **Prospective Cat C** under geometry-breach threshold protocol. |

## 4. Concrete protocol required to unblock genuine external validation

1. **Short-term unblock (Category B, Vibration-only):** Request from Iron Ore Line / Bragança / DLR HavenZuG teams: (a) checksummed repeated runs (`>= 4` passes spanning `>= 2` speeds/directions) with exact `>= 1 kHz` axle/bogie channels, (b) continuous chainage + RTK/odometer residuals, and (c) an **independently surveyed point + negative-interval manifest** locking `[start_m, end_m]` inspected stretches *prior to model inference*.
2. **Minimum sample size (`UNCERTAINTY_AND_DEPENDENCE.md`):** Treating independent corridors (not overlapping windows!) as the primary clustering unit (`~12` sites/corridor, `ICC = 0.05`, `alpha = 0.05`, `80%` power for a `10 pp` paired difference) requires **~`35` independent corridors (`354`–`417` sites)** for confirmatory superiority testing, whereas `1`–`2` external corridors provide a falsifiable **feasibility / zero-shot transfer gate**.
