# Physical Sensor Registration Audit (`Phase B1–B2 & B4`)

## 1. Documented vs Unavailable Hardware Geometry Parameters (`Phase B1`)
Using **Rail-VIVID** (*Nature Scientific Data*, DOI `10.1038/s41597-026-07555-y`), `ORIGINAL_DATASET_README.md`, and raw `Acquisition.py`:

### Verified Specifications
- **Vehicle & Trackbed:** Class 230 battery-electric 2-car shuttle (D78 conversion; 1 car instrumented) on a `1.4 km` segment (`8.88 m` cumulative elevation rise) of the East Broad Top Railroad; incomplete `2x3` factorial speeds `AtoB` (`20.0`, `22.5 km/h`) and `BtoA` (`22.5`, `25.0`, `27.5 km/h`).
- **Published Figure 2 Dimension Labels:** Figure 2 prints overall vehicle/camera schematic dimensions `18.36 m`, `2.84 m`, `3.87 m`, and camera height `1.52 m` @ `15 deg` downward pitch.
- **Six Accelerometer Channel Identities (Table 1):**
  - `Channel 1`: Bogie, Front (`27.5 mV` offset, `800.0 mV/g`)
  - `Channel 2`: Axle, Front (`17.2 mV` offset, `799.6 mV/g`; explicit engine mechanical noise noted in published Table 1)
  - `Channel 3`: Bogie, Back (`11.0 mV` offset, `797.6 mV/g`)
  - `Channel 4`: Axle, Back (`28.9 mV` offset, `795.2 mV/g`)
  - `Channel 5`: Body, Front (`-10.3 mV` offset, `798.8 mV/g`)
  - `Channel 6`: Body, Middle (`27.9 mV` offset, `796.4 mV/g`)
- **DAQ & Filtering Chain:** Silicon Designs 2012 (±5 g) -> AD623A -> MAX7401 (8th-order **Bessel** analog anti-alias filter, linear phase) -> NI cDAQ-9185 (`2000 Hz`, 16-bit) -> post-process `4th-order Butterworth 500 Hz` low-pass filter; Columbus P-7 Pro 1 Hz/1 kHz Kalman GNSS (`< 0.8 m` repeatability).

### Unverified / Unavailable Parameters (Explicitly Blocked)
- **Exact longitudinal offsets $\Delta x_i$ between each accelerometer (`Ch1..Ch6`) and the roof GNSS antenna** are **NOT tabulated** in the paper, README, or metadata (`Figure 2` labels overall frame geometry rather than exact per-channel $\Delta x_i$).
- **Exact `COM3` serial polling latency / USB-serial GNSS buffer skew** on the original acquisition host (no hardware PPS trigger in `Acquisition.py`, where NI cDAQ read `4000` samples/`2.0 s` and `datetime.now()` stamped AFTER buffer return while `ser.readline()` polled in a `time.sleep(0.001)` loop).
- Because these parameters are undocumented, PCMC refuses to invent bogie/antenna coordinates and instead tests empirical registration behavior cleanly.

---

## 2. Timestamp, GNSS Cadence & Chainage Lineage (`Phase B2`)

From `evidence/phase_b_gps_timestamp_audit.csv` across all `20` raw CSVs:
- **DAQ Clock Uniformity:** `dt_min_ns = dt_max_ns = 500,000 ns` (`0.5 ms` = exact `2000.0 Hz`) on all `20/20` runs; total run durations span `173.517 s` (`BtoA_27.5_4`) to `296.514 s` (`AtoB_20_1`).
- **GNSS Upsampling & Flat-Hold Stalls:** Adjacent `(Latitude, Longitude)` points are **not** stepped at `1000` samples (`1 Hz`), confirming post-processed GNSS interpolation (`gps_median_hold_samples = 1.0`, `0.5 ms`); however, **`gps_identical_adj_frac` ranges from `0.0%` (`BtoA_25_4`) up to `7.45%` (`BtoA_22.5_4`)**, with discrete sample-and-hold plateaus up to **`1391` samples (`695.5 ms`)** (`BtoA_22.5_4`) and **`732` samples (`366 ms`)** (`BtoA_27.5_3`).
- **Chainage Monotonicity & Actual Speed Drift:** Window midpoint `chainage_m` is `100%` directionally monotonic along each traversal (`chainage_reverse_step_frac = 0.0` across all `20/20` runs; span `0..1494 m`). Critically, empirical median speeds diverge substantially from nominal `target_speed_kmh`:
  - `AtoB_20_1`: `19.459 km/h` vs `AtoB_20_3`: `23.206 km/h` (`+16%`)
  - `AtoB_22.5_3`: `25.501 km/h` vs `BtoA_22.5_3`: `21.444 km/h`
  - `BtoA_27.5_4`: `35.347 km/h` (median; `+28.5%` above nominal `27.5 km/h`).
- **Synthetic Timestamp Offset Test (`phase_b_summary.json`):** At `speed = 6.25 m/s`, injecting `dt = +0.25 s` shifts `AtoB` window-midpoint location by **`+1.5625 m`** and `BtoA` by **`-1.5625 m`** (`zero_err_m = 0.0 m`, exact match to $\pm v \cdot \Delta t$).

---

## 3. Directional Score-Map Alignment (`AtoB` vs `BtoA`, `Phase B4`)

From `evidence/phase_b_directional_lag_estimates.csv` (comparing continuous `box5` RF score maps across opposing travel directions on outer-train `OOF` splits strictly without test labels):
- **Unlabeled `AtoB` vs `BtoA` spatial cross-correlation reaches `r = 0.8959–0.9586`** across all `9` fold-seed pairs!
- **Estimated directional offset (`best_ab_minus_ba_m`):** Only **`0.0 m` (Fold 2) to `+0.5 m` (Fold 1, Fold 3 seeds 42/44) and `+1.0 m` (Fold 3 seed 43)**, corresponding to a symmetric half-shift of `0.0` to `-0.5 m` (`<= 1` grid bin)!

### Localization Error Budget (Verified vs Uncertain)
| Error Source | Verified Empirical Magnitude | Notes & Epistemic Status |
|---|---|---|
| Window discretization (`0.5 s` @ `19.5–35.3 km/h`) | Spatial span `2.70–4.91 m`, half-stride `0.68–1.23 m` | **Demonstrated** from raw `2 kHz` CSV speeds & `windows.csv` stride `500` |
| Published Columbus P-7 GNSS repeatability | `< 0.8 m` nominal; raw hold stalls up to `~0.7 s` (`~4.5 m` at `23 km/h`) | **Demonstrated** (`gps_max_hold_samples` in CSV) |
| Systematic bidirectional `AtoB` vs `BtoA` lag | `0.0–1.0 m` (`sym <= 0.5 m`), `r = 0.90–0.96` | **Demonstrated small** — rules out a large global directional registration clock offset |
| Single-site `train_median_dx_m` scatter | `IQR = 3.1–10.1 m`; inner-fold median flips `-3.83 m` to `+3.66 m` | **Demonstrated high variance** — prevents stable constant or `v*dt` global correction |
| Exact accelerometer `Ch1..Ch6` to antenna $\Delta x_i$ | Undocumented | **Explicitly blocked** (`10.1038/s41597-026-07555-y` does not publish per-sensor coordinates) |
