# Indian Railways TDMS / ITMS & GPS-OMS Data Ingestion Interface Specification

## 1. Purpose

This document defines the physical and schema requirements for integrating future Indian Railways onboard measurement exports into our **Track Defect Monitoring System (TDMS)** / **PCMC-2** architecture, based strictly on verified engineering documentation (`IR Year Book 2022–23 pp. 117–118`, `IRICEN Track Maintenance Handbook`, `RDSO TM/SM/420 v1.2`, and `RDSO TM/IM/448 Rev. 1:2023` design notes).

> **Deployment Disclaimer:** Because zero public Indian raw ABA + TRC datasets were found (`0 / 20` sources qualified), this interface defines a validated readiness contract and **does not claim empirical validation on Indian Railways tracks.**

---

## 2. Dual-Tier Indian Railway Input Regimes

Indian Railways specifications separate **high-bandwidth track-defect ITMS instrumentation** from **low-bandwidth carbody ride-quality GPS-OMS monitoring**. Conflating the two violates physical Nyquist and suspension-transfer constraints.

| Specification | `RDSO TM/IM/448 Rev. 1:2023` (ITMS + TRC) | `RDSO TM/SM/420 v1.2` (GPS-OMS) |
|---|---|---|
| **Primary Purpose** | Track geometry, rail profile wear, axle-box dynamic impact detection | Coach ride quality, oscillation exceedance alerts (`Green/Yellow/Red`) |
| **Sensor Mounting** | Axle-box (left/right vertical + lateral) & bogie/coach floor + optical gauge/profile | Carbody floor / coach interior (post primary & secondary suspension) |
| **Sampling / Output Basis** | Spatial interval **`0.25 m`** geometry + high-rate ABA (and `200 m` SD TRC summaries) | **`1000 Hz`** internal DAQ -> **`<= 10 Hz` LPF** -> **`100 Hz` (`10 ms`)** logged CSV |
| **Signal Bandwidth (`f_max`)** | Suitable for wheel–rail high-frequency impact (`>= 250–500 Hz` when raw ABA is exported un-decimated) | **Suspension & LPF attenuated (`<= 10 Hz` passband, `50 Hz` Nyquist)** |
| **Location / Chainage Key** | Linear chainage (`km` + `m`) + EN 13848 / IR geometry exceedance blocks | GPS lat/lon + OHE mast / chainage markers (Annexure G Time, Annexure H GPS, Annexure I CSV) |
| **TDMS Compatibility** | **Direct target for TDMS / PCMC-2** (full `6`-feature or robust `IQR/MAD/SE + HF` pipeline if raw ABA >= `1 kHz` is exported) | **Inadequate for rail-head squat/joint localization**; usable only as auxiliary low-frequency comfort / speed-nuisance covariate |

---

## 3. Canonical Adapter Mapping Contract

### 3.1 Mode A — Future `ITMS / TM/IM/448` Raw ABA + TRC Geometry Pair (Full TDMS Target)

When raw axle-box acceleration and aligned TRC geometry exceedances are obtained under institutional collaboration:

1. **Required Waveform Channels:**
   - At minimum `left_aba_z`, `right_aba_z` (vertical axle-box acceleration; optional lateral `aba_y` mapped symmetrically to left/right robust IQR/MAD/spectral entropy).
   - Sampling rate `fs >= 1600 Hz` (or resampled/decimated with zero-phase `500 Hz` anti-aliasing LPF to canonical `2000 Hz`, matching our `OnboardEU` `4 kHz -> 2 kHz` physical bridge).
   - Physical units normalized strictly to **`g`** (`a_mps2 / 9.80665`) with local window median subtraction (gravity DC removal).
2. **Spatial & Speed Registration:**
   - Synchronized encoder distance `chainage_m` (`0.25 m` or continuous interpolated km+m) and `speed_mps`.
   - Enforce stationary speed gate (`speed_mps >= 1.5` m/s, ignoring standstill sensor noise).
3. **Independent Ground Truth Alignment (IRICEN TRC Handbook):**
   - Paired TRC geometry logs: Unevenness (L/R), Twist, Alignment (`3.6 / 7.2 / 9 m` chord), Gauge deviation (`1676 mm` BG nominal), Cross-level, and `200 m` SD block / point exceedance markers indexed by exact `km + m`.
   - Zero use of OMS vibration alerts as "ground-truth defects" (prevents circular vibration-on-vibration label leakage).

### 3.2 Mode B — `GPS-OMS TM/SM/420 v1.2` CSV Ingestion (Auxiliary Ride-Quality Mode Only)

For CSV files conforming to `RDSO TM/SM/420 v1.2` Annexures G/H/I (`10 ms` interval = `100 Hz`, `<= 10 Hz` filtered carbody vertical/lateral acceleration + GPS + event markers):

1. **Explicit Capability Gate:** Reject automatic routing into high-frequency impact TDMS classifiers (`Nyquist = 50 Hz << 250–450 Hz`).
2. **Supported Outputs:** Compute low-frequency RMS / peak ride-index summaries mapped to RDSO thresholds (`Green < 0.19 g`, `Yellow 0.20–0.29 g`, `Red > 0.30 g`) alongside `speed_kmph` and GPS chainage.
3. **Scientific Safeguard:** Any report analyzing `TM/SM/420` logs must state clearly that `<= 10 Hz` carbody monitoring characterizes **vehicle dynamic response**, not calibrated rail-head crack or insulated-joint impact integrity.
