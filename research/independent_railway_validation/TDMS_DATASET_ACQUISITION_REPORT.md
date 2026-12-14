# TDMS Comprehensive Dataset Acquisition Report

Generated: `2026-12-14 09:50 UTC`

## 1. Executive Summary
This acquisition campaign established a verified, deduplicated external storage layout on **`<TDMS_DATA>`** (`exFAT` external USB HDD, keeping `<SYSTEM_DRIVE>` untouched and never duplicating `Rail-VIVID` or `DR-Train`). All newly downloaded artifacts passed size, HTML-error-page quarantine, ZIP-member, and MD5/SHA-256 verification. Strict cryptographic and filesystem separation was enforced between the **10 previously exposed OnboardEU files** (`Y617` schema dev + `9` Phase-J held-out files) and the **15 sealed OnboardEU files**, without ever opening sealed HDF5 payloads.

## 2. Section 14 Quantitative Campaign Summary

| Quantitative Metric | Count / Value | Verification Notes |
|---|---:|---|
| **International datasets/packages reused in place** | `4` (`Rail-VIVID`, `DR-Train`, `CITEF .mat`, `OnboardEU 10`) | `240.70 GiB` deduplicated (`240.3+ GiB` w/ canonical support) |
| **Newly downloaded & verified `<TDMS_DATA>` files** | `14,144` files | `15,694,620,971 B` (`14.617 GiB`), `0` HTML error suspects, `390` dup SHA-256 groups (incl. 4,102 empty `0B` negative `.txt` + Roboflow image clones in `9ht2zvs795`) |
| **OnboardEU sealed HDF5 files verified (`TDMS_SEALED_DATA_MANIFEST`)** | `15 / 15` | `5` corridor-linked (`Y27_*/Y596_*`) + `10` unexposed prefixes (`7 Y*`, `3 X*`) |
| **Syaifudin v4 (`jc2rszd2vj`) verified files** | `59 / 59` (`3.302 GiB`) | Verified `5000 Hz` (`g`) + `10 Hz` strain (`uST`) + `48 kHz` noise; Cat. D only |
| **Indian image/vision secondary datasets (`NWR` + `SRM RailVision`)** | `13,897` files (`3.752 GiB`) | Static visual defect images only (Cat. E); zero vibration |
| **Genuine Indian numerical vibration file (`IITM Ponneri`)** | `1` XLSX (`31,982 x 9` @ `600 Hz`, `4.37 MB`) | Fixed wayside steel bridge span (`8 am local train.XLSX`), Cat. E |
| **Indian prototype & demonstration packages** | `4` (`Zenodo 20080275` + `Tanish2win` + `Snehanaik754` + `Karthik` renamed) | Real C11/Python/ROS prototypes + `4,636`-pt laser CSV + `3`-row demo CSV |
| **Government & Maharashtra Metro official docs on disk** | `5` PDFs + `4` OGD files (`~134 MB`) | `IR Year Book` (w/ CTR/bridge/RKM stats), `IRICEN`, `CSIR-CSIO`, `MMRCL L3`, `MMRDA L5`, `data.gov.in` catalog |
| **Indian Geospatial Railway & Metro Layers (`<TDMS_DATA>/india/geospatial`)** | `18` files (`160.1 MiB`) | `14` IR GeoPortal/GatiShakti/SoI/Bhuvan GeoParquet+GeoJSON + `4` Delhi Metro GIS/GTFS files (CC0) |
| **Restricted leads documented (raw operator data withheld)** | `10` major leads | Open papers + `Strukton RailAI` code downloaded; raw HDF5/TRC withheld |
| **Quarantined / Blocked / Failed probes (`TDMS_DOWNLOAD_FAILURE_REGISTER`)** | `183` logged entries | `RDSO TM/SM/420` (`403`), `PuneMetro ESIA` (`901B HTML`), `EIB` (`404`), `4` paywalled DOIs |
| **Remaining free space on `D:`** | `232.30 GiB` | Clean headroom for future pre-registered processing |

## 3. Critical Provenance & Limitation Findings Verified During Acquisition
1. **Rail-VIVID `800 Hz` vs `2000 Hz` Resolution:** Primary paper (`s41597-026-07555-y.pdf`) and `Acquisition.py` confirm **Silicon Designs 2012** accelerometer `-3 dB` bandwidth is `800 Hz` (flat-compensated up to `1 kHz`), digitized at **`2000 Hz`** via NI cDAQ-9185, with a **`500 Hz`** post-processing Butterworth LPF. No resampling modification was applied.
2. **OnboardEU Corridor & Campaign Coupling:** `dataset_overview.csv` reveals that ALL `Y*` prefixes (`Y27, Y40, Y42, Y43, Y457, Y596, Y617, Y762, Y841, Y1057, Y1063, Y1066`) span the same `2023-09-19 03:44..03:54` through `2024-11-06 21:02..21:11` campaign window (`116-146` journeys), whereas **`X590_33050.h5`, `X1198_2985050.h5`, and `X1417_95050.h5`** come from the separate `Dec 2023 - Sep 2024` campaign (`95-387` journeys). Therefore, only those `3` `X*` sealed excerpts are campaign-disjoint from `Y*`, while `Y40/Y762/Y841/Y1057/Y1063` remain unexposed prefix-locations within the same `Y`-fleet campaign.
3. **Newly Discovered Modalities vs TDMS Scope:** `Figshare 24973911` was empirically audited and downgraded to static `~1 Hz` wayside logging; `MMRCL Line 3 JICA EIA` captures structural PPV (`0.5-10 mm/s`) and `40 Hz` PiP passby predictions (`65-135 VdB`); `NWR 88sh5y3tmj` and `SRM 9ht2zvs795` remain strictly visual RGB benchmarks.

## 4. Next Validated Opportunity (Post-Acquisition)
With zero qualifying public Indian onboard ABA+TRC benchmarks available globally (`0` Category A Indian datasets), TDMS research should pair **cross-vehicle operational nuisance testing (`Syaifudin` `5 kHz` + `DR-Train` `6,170` traversals)** with **pre-registered sealed validation (`X590/X1198/X1417` vs grouped `Y*` clusters)** while preparing a **Dual-Mode ITMS (`TM/IM/448`) + OMS (`TM/SM/420`) adapter** for institutional Indian Railways / MMRCL collaboration.
