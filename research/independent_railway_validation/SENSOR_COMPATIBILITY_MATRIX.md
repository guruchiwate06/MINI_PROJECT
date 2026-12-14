# Sensor Compatibility Matrix & Physical Unit Analysis (Phase H)

**Artifact CSV:** [SENSOR_COMPATIBILITY_MATRIX.csv](SENSOR_COMPATIBILITY_MATRIX.csv)

## 1. Cross-Dataset Modal & Channel Mapping

| Property | **Rail-VIVID** (Source Benchmark) | **OnboardEU (`16980643`)** (Tier B External) | **CITEF (`16569018`)** (Tier C Spectral) | **DR-Train (`5816232`)** (Tier C Auxiliary) |
|---|---|---|---|---|
| **Vehicle Type** | Diesel inspection / bogie wagon (`40–100 km/h`, test runs `20–27.5 km/h`?) | Urban articulated trams (`Hannover/Graz/Basel`, `~2–15 m/s` / up to `70 km/h`) | Passenger/test rail vehicle (`40, 50, 60, 75 km/h`) | In-service Light Rail Vehicles (`LRV4306`, `LRV4313`) |
| **Accelerometer Mounting** | `6` heterogeneous uniaxial stations: `Ch1` Front Bogie, `Ch2` Front Axle (**engine noise**), `Ch3` Back Bogie, `Ch4` Back Axle, `Ch5` Front Body, `Ch6` Mid Body | `6` channels on **Left & Right Axle-Box** (3 axes each: `left/right_acc_vx, vy, vz`) | `2` channels on **Axle-Box Vertical** (`Vi_y` cols 0, 1) + 48 kHz audio `So_y` | `5` ch (`LRV4306`: truck X/Y/Z, cabinet X/Y) or `8` ch (`LRV4313`: body + axle) |
| **Native Physical Units** | **`g`** (`~9.80665 m/s^2`, DC-removed / filtered) | **`m/s^2`** (**DC `+9.81 m/s^2` gravity retained** on `vz`) | **`m/s^2`** (`mean ~ 1.1–1.3`, `std ~ 5.9–9.1`) | Voltage / raw units (uncalibrated between `LRV4306`/`LRV4313` in MCOS header) |
| **Sampling Rate ($f_s$)** | **`2000 Hz`** (`500 Hz` Butterworth LPF documented) | **`4000.0 Hz`** (`2×` Rail-VIVID; downsample `2:1` with anti-alias filter) | **`4000 Hz`** | **`1600 Hz`** (nominal; non-integer timestamps in subsets) |
| **Empirical Baseline IQR (Background)** | `Ch1`: `0.212 g`; `Ch3`: `0.229 g`; **`Ch4` (Back Axle): `0.792 g`** | `Y617` off-defect at `4.65 m/s`: **`0.10–0.12 g`** (`0.97–1.17 m/s^2`) | `40 km/h` run overall `Vi_y`: `4.0–4.3 m/s^2` (`~0.42 g`) | Varies substantially across vehicles & days |

## 2. Critical Compatibility Verdict & Transfer Trap Identified

1. **Scale Covariate Shift Between Unsprung Stations (`0.11 g` vs `0.79 g` vs `0.42 g`):**
   - Because `RF18` (`PCMC-2_perm5_base`) uses **unnormalized raw `IQR` & `MAD` (`12` of its `18` features)**, tree splits calibrated on Rail-VIVID's noisy `Ch4` (`0.792 g` median background) vs damped `Ch1/Ch3` (`0.21–0.23 g` median background) do **NOT** automatically align with OnboardEU's axle-box baseline (`0.10–0.12 g` at `~4.7 m/s`, rising with $v^2$ at faster sites!).
2. **Channel Architecture Mismatch (`6`-station longitudinal car vs `L/R` triaxial axle-box):**
   - Mapping OnboardEU `L/R xyz` into Rail-VIVID's `Ch1..Ch6` carbody/bogie slots conflates lateral/longitudinal axle forces (`vx, vy`) with damped carbody vertical channels (`Ch5/Ch6`).
   - **Cleanest Scientifically Sound Physical Bridge:**
     1. **Unit conversion + anti-aliased decimation (`4000 Hz -> 2000 Hz`, `/ 9.80665`, DC-subtracted per window)**.
     2. **Axle-to-Axle Vertical Transfer (`RF_Axle_Ch4`):** Freeze `RF` (`iqr, mad, entropy`) using strictly Rail-VIVID's clean unsprung axle vertical channel (`Ch4`, zero engine noise, zero carbody mismatch!) and test zero-shot transfer onto OnboardEU `left_acc_vz` / `right_acc_vz` (plus an honest `Arm A1` full-6ch proxy check showing why channel permutation fails without physical invariants).
     3. **Dimensionless & Self-Calibrated Physics Contrast (`PCMC-PhysNorm`):** Evaluate speed-filtered (`v >= 1.5 m/s`), per-pass median/MAD standardized robust amplitude (`IQR`, `MAD`), high-frequency spectral concentration (`250–450 Hz` energy share), normalized Welch entropy drop, and spatial-wavelength (`24–34 mm` / short-wave) contrast — all physically grounded inside Rail-VIVID PCMC Phases E–F before touching any external HDF5 target!
