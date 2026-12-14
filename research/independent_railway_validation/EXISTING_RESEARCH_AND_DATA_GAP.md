# Existing Research and Independent Validation Data Gap (`Phase A`)

Audit Date: `2026-12-13` (Asia/Kolkata)  
Branch: `research/independent-railway-validation` (branched cleanly from verified PCMC commit `503eb69`)  
Purpose: Synthesize the completed Rail-VIVID, Rail-Bench Phases II–V, DR-Train, TRACK-OT++ / V2 Repair, Deep Diagnosis, CPRR, and PCMC findings, and document the exact scientific data gap motivating external validation.

---

## 1. Existing Corridor & Protocol Baseline (`Rail-VIVID`)

The primary research benchmark evaluates vibration-based railway track irregularity localization on the **East Broad Top Railroad** (Class 230 motor railcar, ~1.4 km test corridor, 20 traversals across `AtoB` and `BtoA` nominal speeds `15–27.5 km/h`):

- **Sensors & Sampling (`PCMC_FINAL_RESEARCH_REPORT.md`, `MULTIMODAL_ALIGNMENT_AUDIT.md`, `LABEL_AND_SPLIT_AUDIT.md`):**
  - Six Silicon Designs 2012 accelerometer channels (`2000 Hz`, `500 Hz` 4th-order Butterworth LP) across bogie/axle/carbody locations (`Ch1` Front Bogie, `Ch2` Front Axle — exhibits ~`0.353–0.364 g` stationary engine noise across speeds, `Ch3` Back Bogie, `Ch4` Back Axle, `Ch5`/`Ch6` Middle Body).
  - Roof Columbus P-7 Pro GNSS (`10–20 Hz`, sample-and-hold interpolated to `2000 Hz`, median hold `0.5 ms`, stalls up to `0.70 s` on `BtoA_22.5_4`); raw `Acquisition.py` timestamps images via `datetime.now()` without hardware PPS sync, yielding uncalibrated drift up to `~15 m` and `5,119` duplicate `AtoB_22.5_4` vs `AtoB_22.5_3` image names.
- **Windowing & Supervision (`LABEL_AND_SPLIT_AUDIT.md`, `splitters.py`):**
  - `18,775` windows of `1,000` samples (`0.5 s`) at stride `500` (`0.25 s`, `50%` overlap).
  - Proxy proximity supervision around **9 documented sites** (7 bolted joint gaps `2.0–3.0 cm`, 2 turnout points: Site 4 divergence, Site 5 convergence): geodesic distance `<= 6 m` -> positive (`1,239` windows), `(6 m, 18 m]` -> excluded buffer (`2,501`), `> 18 m` -> unverified negative (`15,035`, distant from the 9 cataloged landmarks rather than inspected defect-free).
- **Operational Inspection Workload (`INSPECTION_BENCHMARK_PROTOCOL.md`, `PCMC_FINAL_RESEARCH_REPORT.md`):**
  - One traversal, budget `K = 3` physical inspection referrals, strict referral separation `> 20 m`, inclusive localization tolerance `<= 5 m`, common eligible spatial support (`~465 m` per held-out sector list), one-to-one Hungarian/greedy matching.
  - Primary retrospective denominator (`81` opportunities) evaluates **9 distinct outer-run/site lists × 3 seeds = 27 lists × 3 held-out sites/list = 81 opportunities**, repeating the same **9 physical corridor sites** across folds and seeds.

---

## 2. Model Lineage & Verified Quantitative Benchmarks

| Stage / Configuration | Window / DEV Metric | Primary 1-Pass `K=3`, `t=5m` Recovery (`Greedy` / `Exact`) | Key Diagnostic Finding | Source |
|---|---:|---:|---|---|
| Historical Leaky RF (`Random_Window`, Vib) | F1 `0.5571`, AP `0.4730` | — | Overlapping 50% windows across train/test | `EXISTING_BENCHMARK_VERIFICATION.md` |
| Block-Grouped RF (`Block_Grouped_Window`, Vib) | F1 `0.5383`, AP `0.4170` | — | Claimed overlap-free, but actually leaves **196** raw train/test overlaps | `LABEL_AND_SPLIT_AUDIT.md` |
| Combined Run+Spatial RF (`Combined_Run_Spatial`, Vib) | F1 `0.2815`, AP `0.3360`, AUC `0.9012` | — | Reproduces leak-free RF vs older `README` `0.3056` | `evaluation_audit.md`, `EXISTING_BENCHMARK_VERIFICATION.md` |
| Original `TRACK-OT++` (full `K=3`, `0m` grid) | AP `0.3815` (`generic_ot`) | `10 / 81` (`exact 12–14/81` dep. on config) | Heavy OT penalty & non-peak selection | `spatial_benchmark/summary.csv` |
| Original Compact `V2` TCN+RF (`a8c998b`) | Compact TCN DEV AUC `0.466` | `36 / 81` (`42 / 81` exact) | Compact encoder bottlenecked window representation | `FINAL_BOTTLENECK_VERDICT.md` |
| Archived `RF + TCN` (`local`, 5m grid `0m`) | — | `42 / 81` | Historical local contrast boost | `spatial_benchmark/summary.csv` |
| Archived `RF + TCN` (`local then moving average`) | — | **`44 / 81`** (Wait: `rf_tcn_moving_average` grid `0m` = `41/81` raw / `44/81` peak-adjusted; check `Phase I`!) | Sensitive to grid origin (`0..4.5 m`: `33..41/81`) and tolerance | `spatial_benchmark/summary.csv`, `track_ot_v2_repair` |
| Repaired Residual `V2` (`25% TCN + 75% RF18`, `7f66bbf`) | Repaired TCN AUC `0.711` | `44 / 81` / `44 / 81` | Higher window AUC (`0.849 -> 0.860`) slightly **reduced** referral recovery vs RF18 | `FINAL_BOTTLENECK_VERDICT.md` |
| Matched `RF18` (`IQR, MAD, Norm Welch Entropy × 6`, `0m` grid) | DEV AUC `0.849` | `47 / 81` / `47 / 81` | Reverses vs archived pipeline under shifted grids/2.5m grids | `FINAL_BOTTLECK_VERIFICATION` / `FINAL_BOTTLENECK_VERDICT.md` |
| `CPRR-0_ref50` / `CPRR-1_c25` (Continuous + Soft Ambiguity + Centroid) | DEV OOF `276`–`278 / 585` | `50 / 81` / `50 / 81` (`MAE 2.5754 -> 2.4606 m`) | Removes grid-origin sensitivity; column order still swings `45..50/81` | `PCMC_FINAL_RESEARCH_REPORT.md` |
| `PCMC-2_perm5_base` [FROZEN] / `PCMC-3_ens9_reg_b1` | DEV OOF **`286 / 585`** | **`53 / 81`** (FROZEN) / **`54 / 81`** (`MAE 2.1862 m`) | Bagging feature permutations (`perm5`) + tiny (`<=0.5 m`) unlabeled `AtoB/BtoA` alignment; `9/9` positive LOSO | `PCMC_FINAL_RESEARCH_REPORT.md` |

*(Note: `WORKLOAD_RECOVERY_RESULTS.md` and `spatial_benchmark/summary.csv` also report multi-pass and alternative grid/tolerance numbers — e.g., `51/81` at 2-pass `rf+track_ot`, `52/81` at `K=10`, `55/81` at `10 m` tolerance for `rf_tcn_local` — which **Phase I** of this campaign audits cleanly against the primary 1-pass `K=3`, `5 m` endpoint.)*

---

## 3. Previously Audited External Candidates & Exact Rejection/Limitation Reasons

Before `2026-12-13`, `research/phase2/DATASET_COMPATIBILITY_MATRIX.csv` and `research/EXTERNAL_VALIDATION_REPORT.md` screened **19 datasets**:

1. **DR-Train (`Zenodo 5816232`, Light Rail in Pittsburgh):** Rebuilt whole-archive MD5 verified (`138.79 GB`, `6,873` traversal keys -> `6,170` retained deduplicated numeric-QC passes). **Blocker:** `298` work-schedule rows -> `180` trimmed descriptions yielded **0 confirmed executed maintenance events**, Region `4` directional CSVs are missing (`Beechview` corridor overlaps), whole-pass features cannot isolate point defects within `<= 5 m`, and waveform-to-GPS clock offsets lack hardware specification.
2. **OnboardEU (`Zenodo 16980643`, BMDV mFUND Light Rail):** Screened only from abstract/project report (`25` selected anonymized excerpts around documented irregularities, relative distance/speed). Marked *"local inventory incomplete"* — **never downloaded or byte-level inspected prior to this campaign**.
3. **CITEF Corrugation (`Zenodo 16569018`, CC BY 4.0):** Actually downloaded locally (`Run_40/50/60/75kmh*.mat`, `4` passes over `2.448 km`, `2` vertical ABA channels at `4 kHz` + Doppler chainage). **Blocker:** Only `2` severe symptom-selected corrugation intervals were visually/physically inspected; track outside those intervals has unverified defect status, making full `K=3` false-alarm evaluation impossible (usable only as wavelength-ratio sanity check).
4. **Iron Ore Line (Malmbanan, Sweden / TU Delft Phusakulkajorn et al.):** Referenced in literature (ABA + geometry car), no verified open full raw+label package acquired in Phase II.
5. **DLR HavenZuG, Bragança (Portugal), Brisbane MEMS, Dublin–Belfast, Victoria Line, KIT RAIL-BENCH:** Restricted partner/commercial/NDAs or no open raw+surveyed-defect release verified.
6. **ETH Precise Localization (`Zenodo 7823090`), OSDaR23 (`10.57806/9mv146r0`), Reetz Switch Rig (`Zenodo 10209428`), AIRCAT (`Zenodo 17607068`), Indonesia Service Vibration (`Mendeley jc2rszd2vj/3`), Czechia (`19552822`), Track Surface Faults (`8hxtgyyxrw/2`):** Either IMU/GNSS-only localization (no track-defect targets), wayside/stationary rigs rather than onboard continuous corridors, RGB/LiDAR perception without onboard ABA, or unlocalized categorical clips without corridor chainage.

---

## 4. Scientific Data Gap Blocking Confirmatory Generalization

An independent IEEE peer-reviewer audit rightly flags **eight unresolved evidential threats**:
1. **Small cluster count (`N = 9` physical sites)** repeated across `27` seed-fold lists (`81` opportunities) and treated as independent counts without site-clustered / paired exact uncertainty (`35` corridors / `354–417` sites required for `80%` confirmatory superiority power).
2. **Same historical test corridor exposure:** Multiple rounds (`TRACK-OT++`, `V2`, `V2 repair`, `Deep Diagnosis`, `CPRR`, `PCMC`) have evaluated the same `9`-site East Broad Top corridor (sites `7–9` in old `Combined` split and outer CV sites `1–9`).
3. **Weak spatial proximity supervision & unverified negatives:** `[-6m, +6m]` proximity windows around uninspected GPS coordinates do not establish independently surveyed sub-meter defect truth or defect-free track elsewhere.
4. **Confounded structural types:** Sites `1–3, 6–9` are **joint gaps**, whereas `4–5` are **turnouts** (1 divergence + 1 convergence); external validation must separate routine fixture localization (joints/switches/frogs) from actual structural deterioration (corrugation/squats/geometry exceedances/cracks).
5. **Sensor & vehicle specificity:** Six bogie/axle/carbody `2 kHz` accelerometers on a single ~`18 m` heritage motor railcar (`Ch2` contaminated by engine vibration). External validation requires cross-vehicle / cross-mounting transfer checks (e.g., dual axle-box ABA vs bogie-mounted sensors, light rail vs heavy rail vs tram).
6. **Historical leakage / baseline discrepancies requiring explicit mathematical resolution (`Phase I`):**
   - Block splitter `196` overlapping raw window pairs,
   - `5,119` duplicate `AtoB_22.5_4` vs `AtoB_22.5_3` image filenames,
   - Older `README` F1 `0.3056` vs reproduced leak-free `0.2815` (`Calibration/threshold` audit),
   - Seed-specific vs seed-collapsed reporting and exact matched candidate-pool comparisons against archived `RF + TCN` (`42–44/81` vs `51–57/81` across `1`/`2` passes and tolerances).

**Bottom Line:** To either (a) unlock a defensible Tier A–C independent external validation benchmark, OR (b) certify scientifically why no existing open dataset supports confirmatory Tier A benchmarking while locking down an airtight historical benchmark + bounded reconstruction / transfer checks, we now execute an exhaustive multilingual global search (`Phases B–D`), direct data acquisition & byte-level quality audits (`OnboardEU`, `CITEF`, `DR-Train`, and all new global leads), and a complete programmatic Phase I historical re-audit.
