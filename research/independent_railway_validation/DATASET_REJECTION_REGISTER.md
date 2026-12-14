# Dataset Rejection Register (Phase E)

All API candidates (`682` raw / `518` unique across `Zenodo`, `Figshare`, `Harvard Dataverse`, `4TU.ResearchData`, `GitHub`, and `Mendeley Data`, filtered to `341` railway-domain records) and curated literature corpora were screened against Tier A–E admissibility requirements. Zero external candidates satisfied Tier A (continuous multi-km onboard corridor + independent physical defect inventory with negative boundaries). Below is the verified rejection register for all Tier D and Tier E corpora.

## 1. Tier D — Structural / Georeferencing / Wayside Context Only (Rejected for Defect Localization Benchmarking)

| Corpus ID | Source / ID | Domain & Physical Content | Specific Rejection Reason |
|---|---|---|---|
| `ONBOARDEU_GEOREF_16368240` | Zenodo `16368240` (`72 MB`) | `52` shunting locomotive journeys (Braunschweig port), `~98.5 Hz` IMU (`acc_x/y/z`, `gyr_x/y/z`), `1 Hz` GNSS, map-matched `track_id` & `track_dist` across `89`-edge switch topology (`braunschweig_port_railway_network.gpkg`) | **Zero defect labels** (navigation/track-selectivity dataset only) and **`~98.5 Hz` sampling** (`~49 Hz` Nyquist, far below rail impact/corrugation frequencies). Retained only as switch-network context. |
| `REETZ_SWITCH_10209428` | Zenodo `10209428` (`113 GB` HDF5) | Full-scale stationary wayside instrumentation at a single railway switch (`plot_data.py`, `README.md`) | Stationary wayside sensors at **1 fixed asset**; cannot evaluate onboard moving-train spatial registration or `K=3` route referral ranking. |
| `ETH_PBL_GITHUB` | GitHub `ETH-PBL/Railway-Precise-Localization` | Locomotive IMU + GNSS landmark matching | Designed for train self-localization (switch/landmark matching); **lacks surveyed physical track defect inventory**. |

## 2. Tier E — Non-Qualifying / Withheld / Incompatible Resources

| Corpus ID | Source / ID | Observed Byte Verification | Specific Rejection Reason |
|---|---|---|---|
| `MADRID_BCN_17607068` | Zenodo `17607068` (`65.56 MB`, `vibration_raw.csv`) | Verified `344,222` rows (`142.37 min`, `40.37 samp/s`, Madrid–Barcelona `lat 40.33..41.70`, `0` NaNs) | **Zero defect labels**, zero track chainage, and **`40 Hz` sampling** (`20 Hz` Nyquist — blind to impact & corrugation bands). |
| `SC_OUTDOOR_20715841` | Zenodo `20715841` (`1.56 MB`, Amin et al. 2026) | Verified `extracted_features.csv` (`274 KB`, `801` 1-sec rows across `267` events × 3 axes) & `pipeline.py` | **Raw waveforms explicitly withheld** (*"available from the corresponding author on reasonable request"*); only `16` pre-computed summary statistics exist, preventing `ROBUST18` extraction or continuous spatial testing. |
| `BONDED_IRJ_23436451` | Zenodo `23436451` (`39.58 MB`, `Dataset.zip`) | Verified `1,260` CSVs (`R1IN/R1OUT/R2OUT` `volt` & `int` counts at `2 kHz`, Vectron `160 km/h`) | **Wayside electrical voltage/current** at a fixed bonded IRJ; non-vibration modality and single stationary asset. |
| `TRACKSIDE_17091186` | Zenodo `17091186` (`72.08 MB`, `recordings.txt.zip`) | Verified `recordings.txt` (`unixtime`, `us`, `3-axis accel` at `~90 Hz`) + `27` indices (`indices.txt`) | **Stationary wayside sensor** tracking `27` train passages only; no rail defect annotations and `~90 Hz` sampling. |
| `INDONESIA_MENDELEY` | Mendeley `jc2rszd2vj` (`~1.5 GB`) | API metadata verified (`CC-BY-4.0`, 1067 mm gauge coach floor) | Labels classify **vehicle motion states** (accelerating, decelerating, cruising, curving), not track defects; lacks GPS/chainage. |
| `BRIDGES_24898909` / `6782319` | Zenodo `24898909` / `6782319` | API metadata verified | Stationary **railway bridge structural health monitoring** (modal bridge vibration / virtual axle counting), not rail surface defect scanning. |
| `MBM_SIM_13161516` | Zenodo `13161516` (`186 KB` PDF + 4 XLSX) | Downloaded & inspected XLSX tables | Purely **synthetic multibody dynamic simulation** tables; banned as substitute for independent physical validation. |
| `PRIOR_RESTRICTED_LITERATURE` | Malmbanan / TU Delft ABA / HavenZuG / Transport Canada IRJ | Literature & deliverable checks | Public downloadable archives containing **both** raw multi-kHz onboard vibration **and** independently surveyed track defect coordinates do not exist; author contact prohibited by protocol. |
| Remaining API Screening Pool (`~325` hits) | Zenodo / Figshare / Dataverse / 4TU / GitHub | Automated + manual keyword & resource-type screen | Software tools, bridge/wayside/vision/bearing datasets, patent PDFs, or papers lacking raw+GT downloads. |
