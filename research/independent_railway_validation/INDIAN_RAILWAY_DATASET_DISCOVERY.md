# Indian Railway Vibration and Track Geometry Dataset Discovery & Verification Report

## 1. Executive Scientific Verdict

**Qualifying Public Indian Datasets Found: `0 / 20` audited Indian institutional leads (`0` Tier A, `0` Tier B, `0` Tier C).**

An exhaustive programmatic and institutional search across Indian Railways / RDSO documentation, IRICEN handbooks, CSIR-CSIO archives, IITs (Madras, Kanpur, Roorkee, Bombay, Kharagpur), NIT Jalandhar, Zenodo (`282` Indian-query records), Figshare (`2`), GitHub (`7` repositories inspected to source files), OpenAlex (`50` India-affiliated works), Mendeley Data (`4` India queries, plus direct API inspection of `hh52mhtndg.2` and `88sh5y3tmj.2`), Harvard Dataverse (`4` India hits), `data.gov.in` OGD India (`414` railway / `87` track / `62` gauge / `95` metro / `0` axle or accelerometer resources), Kaggle, Shodhganga, IEEE DataPort, Mumbai Metro (MMRCL), and Pune Metro (`Maha-Metro`) establishes the following:

1. **India actively operates the exact instrumentation required by our TDMS architecture**, notably Indian Railways' **Integrated Track Monitoring System (ITMS, `RDSO TM/IM/448`)**, **Track Recording Cars (TRCs)**, and **GPS-based Oscillation Monitoring Systems (`RDSO TM/SM/420 v1.2`)**.
2. **None of these systems publish raw downloadable timeseries waveforms or aligned track-defect exceedance coordinates to the public.** All downloadable Indian artifacts are either official PDFs/specifications, wayside bridge SHM (`1` bridge span), static trackside vision photographs (`7,585` images), timetable/station JSONs, student hardware prototypes with empty or `3`-row demo CSVs, or closed-access/analytical simulation papers.
3. **Methodological decision preserved:** Development and physical external validation remain anchored on **Rail-VIVID** and **OnboardEU (Tier B, 25 sites)** alongside spectral physics corroboration (**CITEF, Tier C**). Our paper and TDMS software interface will explicitly support future ingestion of Indian **`TM/IM/448`** and **`TM/SM/420`** formats while **stating unambiguously that Indian field validation is not claimed** pending institutional TRC/ITMS access.

---

## 2. Quantitative Audit Summary

### 2.1 Multi-Repository Programmatic Search Totals

| Repository / API | Queries / Scope | Total Returned | Engineering / Onboard Vibration + GT Qualified | Key Blocking Finding |
|---|---|---:|---:|---|
| **Zenodo API** | `17` India-focused queries (IR, RDSO, IRICEN, IITs, CSIO, ITMS, TRC, OMS, metro) | `282` | `0` | `1` student narrow-gauge ITMS PDF (`20080275`, 364 KB, no CSV/MAT data) |
| **Figshare API** | `8` India railway queries | `2` | `0` | Simulation / non-waveform records only |
| **GitHub API** | `5` targeted India ITMS/trolley/rail queries | `7` | `0` | Firmware (`karthikeyaburra`), `3`-row CSV (`Tanish2win`), laser profile sample (`Snehanaik-754`), timetables (`datameet/railways`) |
| **OpenAlex (`country:IN`)** | `4` India TRC/ITMS/OMS/ABA queries | `50` | `0` | Paywalled (`is_oa=False`) or analytical/wayside only |
| **Mendeley Data API** | `4` India keyword searches + `2` DOI inspections | `0` search / `2` curated | `0` | Ponneri (`hh52mhtndg.2`: wayside 600 Hz bridge SHM, HTTP `403`/request); NWR (`88sh5y3tmj.2`: `7,585` vision images) |
| **Harvard Dataverse API** | `4` India railway queries | `4` | `0` | Historical/economic GIS shapefiles (`doi:10.3886/E198347`, `E114777`) |
| **`data.gov.in` OGD India** | `dmspublic/v1/resources` title filters (`railway`, `track`, `gauge`, `metro`, `axle`, `accelerometer`, `derail`, `oscillation`, `vibration`, `rdso`, `itms`) | `414` railway / `87` track / `62` gauge / `95` metro / `0` axle or accel | `0` | Macro statistics & budgets; `track` returned Fast Track Special Courts; `itms` (`2`) returned road traffic e-challans |
| **Kaggle** | `shambhurajejagadale/indian-railway-failure-detectionmaintenance100k` | `1` | `0` | Public API HTTP `403` (auth required); tabular maintenance ops, not waveform time series |

### 2.2 Direct Verification of Official Indian Railways & Institutional Sources

1. **Indian Railways Integrated Track Monitoring System (ITMS) & TRCs (`IR Year Book 2022–23`)**
   - **Verified file:** `IR_Year_Book_2022_23_English.pdf` (`2,652,056 B`, `184 pp.`, SHA-256 `9d20bf25ddb1e38f4c4826a01d536821e5e5b28cad680924d44d3d49e264e3df`).
   - **Verified evidence (`pp. 117–118`):** Documents `3` ITMS cars fitted with inertial + laser/camera subsystems collecting track geometry, rail profile and wear, **axle-box acceleration**, coach-floor acceleration, clearance/MMD LiDAR, and line-scan/rear video; reports `2,21,175 km` TRC recording and `TL-90` speed-limit monitoring across ~`47,000 track km`, plus oscillation trials on `Mahoba–Khajuraho` and `Sahnewal–New Morinda`.
   - **Access barrier:** Internal operational enterprise data; zero public raw waveform or geometry exceedance files.

2. **IRICEN Pune Track Recording Car (TRC) Handbook**
   - **Verified file:** `IRICEN_Handbook_Track_Maintenance_v1.pdf` (`14,434,530 B`, `608 pp.`, SHA-256 `1aa224cea09b1f3897721c5e01e1d1df8a88ec424ba687896fdeab61890641b9`).
   - **Verified specifications:** TRC geometry includes unevenness (L/R), twist, alignment (`3.6/7.2/9 m` chord versines), gauge, and cross-level aggregated over `200 m` standard deviation blocks and peak exceedances.
   - **Access barrier:** Portal paths `/iricen/Publications`, `/iricen/Download`, and `/iricen/books.html` all returned HTTP `404`; handouts reside behind internal member login (`IRCEP`). Zero public exceedance logs exist.

3. **RDSO GPS-Based Oscillation Monitoring System (`TM/SM/420 v1.2`, July 2023)**
   - **Access check:** `https://rdso.indianrailways.gov.in/uploads/final%20e%20off%202023%20GPS%20oms.pdf` returned HTTP `403` WAF block to automated HTTP clients; public specification structure was cross-verified via indexed technical summaries.
   - **Technical parameters & physical mismatch:** Samples internally at `1000 Hz` and logs at `10 ms` (`100 Hz`) after a `<= 10 Hz` carbody low-pass filter, exporting Annexure G (Time Mode), Annexure H (GPS Mode), and Annexure I CSV records with Green (`< 0.19 g`), Yellow (`0.20–0.29 g`), and Red (`> 0.30 g`) event bins. Because carbody suspension attenuates rail-head impact energy above `10–20 Hz` and logging is capped below `50 Hz` Nyquist, GPS-OMS exports measure **ride quality**, not the **`250–450 Hz` wheel–rail impact band** isolated in TDMS/ABA detection.

4. **CSIR-CSIO Portable Oscillation Monitoring System (`AR 2006–07`)**
   - **Verified file:** `CSIR_CSIO_Annual_Report_2006_07.pdf` (`95,425,943 B`, SHA-256 `19db89fa8d08527214830cbf1be348771d1805f646577282d674066ccc5c2cf5`).
   - **Verified evidence:** CSIR-CSIO Chandigarh (`S. K. Mittal` et al.) built an 89C52-microcontroller triaxial portable OMS (`up to 1 g`) tested with RDSO on `Kalka–Ambala` and `Ambala–Jalandhar`. Raw recordings were never released publicly.

5. **IIT Madras Ponneri Bridge SHM (`Frontiers 2019` / `10.17632/hh52mhtndg.2`)**
   - **Verified file:** `frontiers_ponneri.pdf` (`10,735,578 B`, `14 pp.`, `10.3389/fbuil.2019.00148`, SHA-256 `9a6dd5a23fda21579356e58e76213affd3e3479e28f1839862c02336512e0393`).
   - **Exclusion criteria:** Stationary wayside structural health monitoring on `18.3 m` Span 1 of Ponneri steel plate-girder bridge (Tamil Nadu) using `16` strain gauges and `8` accelerometers (`600 Hz`, HBM QuantumX) over `31` trains during loose-rivet repair (~40 rivets). Not onboard, no vehicle speed/chainage, and Mendeley file `8 am local train.XLSX` (`4,374,658 B`, SHA-256 `a9b2f9c34853fbb49e157c797931ef5528f4bde2b5e31b25c1ef8a3edc51eadb`) returned HTTP `403` to CLI download and states "available on request from corresponding author."

6. **North Western Railways Track Defect Dataset (`10.17632/88sh5y3tmj.2`)**
   - **Verified API metadata:** `479.8 MB`, `7,585` RGB defect photographs with YOLOv8 annotations. Zero time-series signals or chainage-indexed vibration.

7. **IIT Kanpur (`10.1007/978-3-030-77234-5_20`), IIT Roorkee, NIT Jalandhar & Student GitHub/Zenodo Prototypes**
   - **`tum_kumawat_iitk_2021.pdf`** (`574,675 B`, `12 pp.`, SHA-256 `ee4d4a65274012d64fdea3241e27ee8c2a9cafa8da4c52ddc3c40d190a6e7f6c`): Verified by full PDF read to be Part 1 analytical Euler–Bernoulli / Pasternak viscoelastic simulation; scale-model (`1:87`) and field measurements at **IEV Stuttgart (Germany)** are explicitly noted as ongoing future work (`p. 2`, `p. 10`), not Indian Railways data.
   - **Paywalled / blocked papers:** `10.1088/1361-6501/aabe48` (Chellaswamy et al. 2018, IOP landing HTML `183,662 B`), `10.1109/jsen.2019.2942317` (RDSO Lathe & Gautam 2019, OpenAlex `is_oa=False`), `10.1007/s42417-026-02910-0` / `02867-0` (IIT Roorkee, `is_oa=False`), `10.1016/j.jer.2023.08.017` (NIT Jalandhar LHB coach, HTTP `403` on ScienceDirect PDF) have zero companion public archives.
   - **GitHub & Zenodo prototypes inspected to byte level:**
     - `Zenodo 20080275` (`364,113 B` PDF): Student `762 mm` ESP32+MPU6050 concept (`V_mag > 2.5 g`), zero attached CSVs.
     - `Tanish2win/ITMS-IRIS-Rail-Track-Monitor`: Useful software blueprint referencing `RDSO TM/IM/448 Rev. 1:2023`, but `sample_track_data.csv` (`204 B`) holds only `3` illustrative rows (`123.0`, `123.25`, `123.5 m`).
     - `Snehanaik-754/...SIH2025-`: Contains `cropped_points.csv` (`54,463 B`, `4,636` lines of `(X_mm, Y_mm)` static laser rail-profile points) and Jetson/Xsens ZMQ scripts without real onboard acceleration logs.
     - `karthikeyaburra/Smart-track-trolley`: C11 ESP32-IDF firmware (`100 Hz` MPU6050 + ADS1115 gauge probe), zero recorded datasets.
     - `datameet/railways`: Schedules (`82.17 MB`), stations (`1.86 MB`), trains (`14.77 MB`), zero infrastructure signals.
   - **Metro / Urban Rail (`MMRCL` & `Maha-Metro`):** Public disclosures contain Environmental Impact Assessments / DPR axle-load (`<=16–17 t`) and construction peak particle velocity (PPV) criteria only; zero open operational ABA or TRC exports.

---

## 3. Research & Paper Governance Conclusions

1. **No False Indian Validation Claims:** All external physical claims in our manuscript remain grounded strictly on `Rail-VIVID` (historical benchmark), `OnboardEU` (`Tier B`, `25` sites), and `CITEF` (`Tier C`, `2` corrugation segments).
2. **Engineering Readiness via Standard Interfaces:** Designing our TDMS data ingestion schema to natively map **`RDSO TM/IM/448`** (`0.25 m` spatial-interval axle-box + TRC geometry) while explicitly flagging bandwidth separation for **`RDSO TM/SM/420`** (`100 Hz` / `<= 10 Hz` carbody ride-quality CSV) ensures immediate deployability when institutional Indian Railways data sharing is secured (see `INDIAN_TDMS_DATA_INTERFACE_SPEC.md`).
3. **Smartphone Crowd-Sensing Clarification:** Opportunistic passenger smartphone accelerometers inside Indian coaches experience secondary & primary suspension filtering plus `50–200 Hz` typical sampling and zero independent TRC defect survey; they cannot substitute for high-frequency (`>= 1–4 kHz`) axle-box TDMS validation without paired TRC geometry logs.
