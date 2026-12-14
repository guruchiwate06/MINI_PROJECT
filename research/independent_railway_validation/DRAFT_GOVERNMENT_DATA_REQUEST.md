# DRAFT GOVERNMENT DATASET & TECHNICAL INTERFACE REQUEST

> **STATUS: DRAFT FOR INTERNAL REVIEW ONLY — DO NOT SUBMIT WITHOUT EXPLICIT USER APPROVAL.**

---

## 1. Document Metadata & Proposed Addressees

- **Project Objective:** Scientifically validated, physically justified, engineer-in-the-loop Onboard Track Defect Monitoring System (TDMS) research for Indian Broad Gauge (`1676 mm`) and Indian urban metro networks.
- **Candidate Institutional Addressees:**
  1. **Research Designs & Standards Organisation (RDSO), Lucknow** — Track Directorate / Instrumentation & Testing (`TM/IM/448` ITMS, `TM/SM/420` GPS-OMS).
  2. **Indian Railways Institute of Civil Engineering (IRICEN), Pune** — Track Recording Car (TRC) & Maintenance Engineering Standards.
  3. **Centre for Railway Information Systems (CRIS), New Delhi** — Track Management System (TMS) / Indian Railways GeoPortal asset linkage (`distkm`/`distm` verification).
  4. **Maharashtra Rail & Metro Authorities** — Mumbai Metro Rail Corporation Limited (**MMRCL**, Line 3 context), **Maha-Metro** (Pune / Nagpur), and **Central / Western Railway** Engineering Divisions.

---

## 2. Why Publicly Available Data Is Insufficient (Verified Audit Evidence)

Across comprehensive international and Indian public-data discovery campaigns (`368+` global records, `699` `data.gov.in` railway resource metadata entries, `22` CC0 geospatial layers from IR GeoPortal / PM GatiShakti / Survey of India / ISRO Bhuvan, and `20+` audited institutional leads):

- **Zero (`0`) public Indian datasets** currently provide raw high-rate onboard axle-box acceleration (`ABA >= 1.6 kHz`) paired with independently verified Indian track geometry or maintenance work-completion records.
- Accessible Indian government engineering datasets are currently restricted to:
  - Spatial infrastructure layers (`IR_Tracks.parquet`, `IR_Track_POIs.parquet` with `698,972` asset locations including turnouts, curves, SEJs, level crossings, bridges, KM posts), which represent **engineered track singularities** rather than verified defect ground truth;
  - Aggregate parliamentary / statistical summaries (`data.gov.in` catalog entries gated behind API keys or interactive usage forms);
  - Public handbooks and EIAs (`IRICEN Track Maintenance Handbook`, `IR Year Book 2022-23`, `MMRCL Line 3 JICA EIA`).
- Accessible low-bandwidth `GPS-OMS` (`RDSO TM/SM/420 v1.2`) specifications apply a `<= 10 Hz` low-pass filter on coach-body acceleration (`100 Hz` logged CSV), which physically attenuates `250-450 Hz` wheel-rail impact signatures caused by short-wavelength squats, rail corrugation, and insulated-joint impacts.

---

## 3. Specific Data Requested for Authorized Academic Research

We respectfully request non-sensitive, de-identified sample or corridor subsets under an appropriate institutional NDA / MoU:

### Package A — De-identified Raw `ITMS` (`RDSO TM/IM/448`) + Paired `TRC` Ground Truth (Primary TDMS Validation)
1. **Un-decimated Onboard Vibration Waveforms:** Left/right vertical (and, where available, lateral) axle-box acceleration sampled at raw `>= 1.6-2.0 kHz` (before `0.25 m` spatial RMS aggregation), with explicit calibration units (`m/s^2` or `g`), sensor mounting location, and speed trace (`km/h` / `m/s`).
2. **Synchronized Linear Chainage & Geometry (`0.25 m` / `200 m` TRC):** Corresponding Track Recording Car (TRC) parameters (`Unevenness L/R`, `Twist`, `Alignment` on `3.6/7.2/9 m` chords, `Gauge` deviation around `1676 mm` BG, `Cross-Level`) and `200 m` SD block / point exceedance markers indexed by `km + m`.
3. **Executed Track Maintenance & Defect Verification Logs:** Verified field inspection / ultrasonic flaw detection (USFD) / rail grinding / tamping / Complete Track Renewal (CTR) completion dates and `km + m` intervals (explicitly separated from scheduled/unverified notices and normal turnout/SEJ/bridge singularities).

### Package B — Representative `GPS-OMS` (`RDSO TM/SM/420 v1.2`) CSV Exports (Mode B Interface Verification)
- Sample anonymized Annexures G/H/I journey CSV exports (`100 Hz` / `10 ms` low-pass filtered carbody vertical/lateral acceleration, GPS lat/lon, OHE mast/chainage, Green/Yellow/Red alerts) solely to verify software schema ingestion compatibility, speed-regime normalization, and ride-quality reporting (not for high-frequency rail defect claims).

### Package C — Official Specification & Asset-Attribute Verification
- Unredacted technical data-packet schema annexures of `RDSO TM/IM/448 Rev. 1:2023` and `RDSO TM/SM/420 v1.2` (to replace provisional parameter assumptions with authoritative binary/CSV specifications).
- Registration tolerance bounds linking `IR GeoPortal` / `TMS` chainage (`tmssection`, `distkm`, `distm`, turnouts `pncno`, `sejno`, `bridgeno`, `lcno`) to TRC physical survey monuments.

---

## 4. Scientific Governance, Limitations & Ethical Commitments

- **Honest Capability Disclosure:** Our current research establishes cross-dataset physical normalization feasibility and exposes benchmark evaluation pitfalls on international light-rail/metro cohorts (`Rail-VIVID`, `OnboardEU`, `CITEF`). We make **no claim** of operational readiness or validated accuracy on Indian Railways broad-gauge or Mumbai/Pune metro tracks.
- **Human-in-the-Loop Scope:** Any prospective prototype targets **engineer-reviewed inspection prioritization** (fixed-budget referral ranking) and **not** autonomous safety-critical train-control or maintenance sign-off decisions.
- **Pre-Registered Evaluation:** Before touching any granted Indian validation corridor, endpoints (`5 m / 10 m / 15 m` matching tolerances), frozen baseline comparators (including matched smoothed-energy rules), and corridor-grouped splits will be pre-registered to prevent retrospective threshold tuning or leakage.
- **Data Protection:** Raw institutional waveforms will remain encrypted on local research storage, will never be committed to public version-control repositories, and will be cited strictly in accordance with institutional attribution guidelines.

---

*Prepared internally as a clean technical request template. Do not transmit or submit to any government portal or authority without explicit authorization.*
