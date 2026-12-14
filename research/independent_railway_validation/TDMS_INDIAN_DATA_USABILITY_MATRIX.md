# Indian Railway Data Usability Matrix for TDMS

| Evaluation Dimension | Current Evidence Status | Directly Usable Indian Assets | Strict Scientific Boundary |
|---|---|---|---|
| **1. High-frequency axle-box analysis** | **BLOCKED (No public data)** | None (all 0 public Indian ABA waveforms found) | `TM/IM/448` ABA adapter can be pre-built & synthetic-tested; empirical accuracy cannot be claimed |
| **2. Low-frequency carbody analysis (`<= 10 Hz`)** | **INTERFACE READY ONLY** | `RDSO TM/SM/420 v1.2` documented spec, `CSIR-CSIO AR 2006-07` narrative | `50 Hz` Nyquist / `10 Hz` LPF cannot localize `250-450 Hz` squats or joints |
| **3. Track geometry compatibility** | **SCHEMA VERIFIED** | `IRICEN Handbook` (`608 pp.`, `200 m SD`), `Tanish2win` 3-row demo CSV | Defines Indian TRC exceedance GT format; zero real TRC CSV logs available |
| **4. Sensor calibration & sampling** | **PROTOTYPE + PARTIAL** | `IITM Ponneri 8 am local train.XLSX` (`600 Hz`), `Snehanaik754` Xsens C++ | Ponneri is wayside bridge SHM (`600 Hz`), not bogie/axle-box calibration |
| **5. Structural / wayside vibration** | **SECONDARY DATA ON DISK** | `IITM Ponneri` (`31,982 x 9`), `MMRCL L3` (`0.5-10 mm/s`, `40 Hz PiP`) | Structural & EIA ground-borne response only; never equate with rail-surface defects |
| **6. Track defect taxonomy** | **VISION CORPORA VERIFIED** | `NWR 88sh5y3tmj v2` (`10` classes `0..9`), `SRM 9ht2zvs795 v1` (`13,896` files) | Visual defect classes lack paired vibration signatures |
| **7. Signal-processing compatibility** | **UNIT-TESTABLE ONLY** | `600 Hz` Ponneri XLSX + `4,636`-pt laser CSV (`gh_sneha_cropped_points.csv`) | Cannot benchmark spectral wavelength or ABA impact filters on Indian rail tracks |
| **8. Government export formats** | **DOCUMENTED** | `IRICEN Handbook`, `IR Year Book 2022-23`, `MMRCL/MMRDA EIAs` | Raw `TM/IM/448` / `TM/SM/420` PDFs blocked (`403 WAF`); exact binary offsets provisional |
| **9. Prototype integration** | **CODE ON DISK** | `Snehanaik754` (`Jetson/Xsens/LiDAR`), `Karthik` (`ESP32-IDF`), `Tanish2win` (`FastAPI`) | Lab/hackathon integration prototypes; require hardware calibration |
| **10. Independent model validation** | **NOT POSSIBLE YET** | **Zero** Indian corpora qualify for Category A/B validation | Requires formal institutional MoU (RDSO/IRICEN/MMRCL/Maha Metro) |
