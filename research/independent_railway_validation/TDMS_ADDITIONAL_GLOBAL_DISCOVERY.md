# Additional Global & Restricted Lead Discovery Audit

## 1. Supplementary Repository Searches Conducted
Targeted API queries were executed across **Zenodo (`dataset` records)**, **Figshare v2**, **Harvard Dataverse**, **Crossref**, and **GitHub** covering axle-box acceleration, rail corrugation, track irregularity, and Chinese/Japanese/Korean/European railway campaigns (`D:metadata/supplementary_discovery.json`, `supplementary_details.json`).

## 2. Newly Acquired / Classified Items Beyond Legacy Baseline
1. **Newly Verified Public Ref/Auxiliary Packages Downloaded:**
   - **Figshare `24973911`** (`The vibration sensor on railway lines`, CC BY 4.0, `70` CSV/XLSX files): Direct inspection proved irregular `~0.7-1.5 Hz` stationary wayside logging (`~1 g` static baseline) without train speed, chainage, or defect labels -> classified **Category E (Auxiliary static noise only)**, rejected for TDMS.
   - **Figshare `29147630`, `27845625`, `13440698`, `33353292`, `33353289`**: Downloaded `5` verified CC-BY PDFs covering squat RCF crack propagation, short-wavelength irregularity impact, `P1/P2` forces, and curve-squeal datasheets -> **Category G**.
   - **Open-access ABA & Strukton Reference Code (`restricted_leads/`)**: `Sensors 2017` TU Delft crossings ABA (`16.39 MB`), `Applied Sciences 2021` Korean squat ABA (`5.28 MB`), `Mathematics 2025` CITEF (`7.72 MB`), and `wasimahmadpk/strukton_project` ProRail Strukton `RailAI` code (`0.60 MB`, confirming ProRail HDF5 waveforms & `SEG/POI` CSVs withheld from Git).
   - **Maharashtra Metro Official Safeguard Docs (`india/maharashtra_metro/`)**: `MMRCL_MumbaiMetroLine3_JICA_EIA.pdf` (`11.98 MB`, `215 pp.`) and `MMRDA_MML5_AIIB_ESDDR_2023.pdf` (`7.90 MB`, `138 pp.`).
   - **SRM University AP `RailVision` (`Mendeley 9ht2zvs795 v1`)**: Screened & queued/acquired (`13,896` RGB + YOLO label files, including `0`-byte negative background `.txt` annotations and `3` duplicate filenames disambiguated by Mendeley file ID); metadata confirms **mixed Indian and international** track crack photos -> **Category E**.
2. **Verified Public But Out-of-Scope / Restricted Discoveries Logged Without Full Blob Download:**
   - `Zenodo 4872772` (`Rail-5k`, China surface defect images) & `Zenodo 18831526` (`BogieSeg`, bogie/wheel defects): Confirmed `access_right=restricted` (`0` open files).
   - `Zenodo 25159971` (`Full-scale modeling of ballasted bridge tracks`, `521 MB`) & `Zenodo 24898909` (`Vibration of five railway bridges`, `1.12 GB`): Bridge structural dynamics / thermal modeling, outside onboard rail-surface defect scope.
   - `Harvard Dataverse` (`20` hits) & non-railway `Figshare` biomedical/drought hits: Zero open continuous onboard ABA defect benchmarks.
