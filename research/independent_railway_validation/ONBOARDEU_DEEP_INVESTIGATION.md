# OnboardEU Deep Investigation (Phase D & Tier-B Assessment)

**Primary Corpus:** Zenodo `16980643` (*OnboardEU: Urban light rail vehicle-track interaction for infrastructure condition monitoring*, CC-BY-4.0, AIT & DLR, grant `01F2192A`).  
**Companion Documentation:** `OnboardEU_Schlussbericht_v1.0.pdf` (`57` pages, `6,509,480 B`, verified), `general_metadata.toml`, `README.md`, `dataset_overview.csv` (`25` locations), Zenodo `16368240` (`89`-edge Braunschweig switch network + IMU/GNSS).

## 1. Corpus Scope & Measurement Fidelity (Byte-Verified)

- **Physical Scope:** **`25` documented track irregularity locations** collected between `2023-09-19` and `2024-11-06` across European urban light-rail networks (`Hannover`, `Graz`, `Basel` per closing report; `1–2` instrumented vehicles per location, `2–387` journeys per site, `>3,500` total passes).
- **Exact HDF5 Schema (`Y617_3285050.h5` verified):**
  - Hierarchy: `<vehicle_id>/<journey_idx>` (compound HDF5 dataset per journey).
  - Channels (`float`, `0` NaNs): `left_acc_vz`, `right_acc_vz`, `left_acc_vx`, `right_acc_vx`, `left_acc_vy`, `right_acc_vy` (vehicle-frame axle-box acceleration in **`m/s^2`**; DC gravity `~9.81 m/s^2` retained on vertical channels!), `speed` (`m/s`), relative `distance` (`m`), `time_seconds` (`s`), `unixtime_seconds` (`s`).
  - Sampling frequency: Exact **`4000.0 Hz`** (`2×` Rail-VIVID's `2000 Hz`). Closing report p. 30 documents hardware (`200g`/`40g` MEMS triaxial axle-box accelerometers; optional `8000 Hz` single-Z channel downsampled/aligned to `4000 Hz` in release).
- **Defect Taxonomy Across the 25 Sites (`phase_fh_metadata_audit.json`):**
  - **Corrugation (`14` sites):** `Y27_1545050` (9 m), `Y27_18650100` (86 m on 150 m excerpt), `Y617_3285050` (30 m narrow curve), `Y457_545050` (14 m), `Y762_335050` (7 m + joint), `Y841_1705050` (10 m + squats + broken rail), `Y1063_75050`, `Y596_1545050` (6 m), `Y596_1705050` (6 m), `Y596_2505050` (4 m), `X1417_95050` (21 m), plus adjacent spots.
  - **Rail Joints (`4` standalone + `2` co-occurring):** `Y1066_1475050`, `Y1066_1625050`, `Y1066_1765050`, `Y1057_245050`.
  - **Broken Rails (`3` primary + `2` co-occurring):** `X1666_175050` (2 spots 13.3 m apart), `X1198_2985050` (2 spots 1.6 m apart), `X590_33050` (4 spots: 4.5, 9.3, 12 m apart), plus `Y841_1905050` & `Y596_2315050`.
  - **Squats (`2` standalone + cluster):** `Y40_285050` (2 spots 12 m apart), `Y596_4325050`.
  - **Worn Frog / Switch (`1` site):** `Y43_15050`.
  - **Slab-to-Ballast Transition (`1` site):** `Y42_235050`.

## 2. Corridor Continuity & Stitching Discovery (`dataset_overview.csv`)

While each file spans **`[-50 m, +50 m]`** (`100 m`, except `Y27_18650100` `150 m`), four track prefixes contain sequential journeys separated by `1.4–23.2 s` on the **exact same train passes** (identical first/last UNIX timestamps offset by monotonic travel time):
- **`Y1066` (`3` joints, `131` shared journeys):** `147 -> 162 -> 176` (`t_0 = +0.00 s -> +1.68 s -> +3.11 s`; consecutive overlap every `~15 m`!).
- **`Y841` (`3` sites, `144` journeys):** `164 -> 170 -> 190` (`+0.00 s -> +0.82 s -> +3.57 s`).
- **`Y596` (`5` sites, `133–138` journeys):** `154 -> 170 -> 231 -> 250 -> 432` (`+0.00 s -> +2.20 s -> +10.45 s -> +12.97 s -> +36.21 s`).
- **`Y27` (`2` sites, `146` journeys):** `154 -> 186` (`+0.00 s -> +2.27 s`).

This proves `Y1066`, `Y841`, `Y596`, and `Y27` are not isolated disconnected spots — they form overlapping multi-hundred-metre light-rail corridor slices across multiple sequential passes!

## 3. Empirical Signal Response Inside `Y617_3285050.h5`

Direct bin-by-bin analysis across `Y617` (`vehicle06`, `2` journeys, constant `4.52–4.80 m/s` through `[-30, +20) m`):
- Off-defect constant-speed baseline (`[-30, -10) m`, `~4.65 m/s`): vertical axle-box `IQR = 0.97–1.17 m/s^2` (`0.10–0.12 g`).
- Defect zone (`[-10, +15) m`, `~4.74 m/s`): vertical axle-box `IQR` jumps **`~9×` to `4.54 -> 7.13 -> 7.14 -> 10.00 m/s^2` (`1.02 g` peak at `[+5, +10) m`)**, confirming genuine defect signal independent of speed variation.
- Low-speed pitfall identified at `[-45, -40) m`: vehicle slows to `0.43 m/s` (`IQR = 0.054 m/s^2`), proving a **strict speed gate (`>= 1.5 m/s`)** is mandatory so tram stops do not bias excerpt baselines.

## 4. Why OnboardEU Qualifies as Tier B (Not Tier A)

1. **Spatial Window Truncation (`100 m` centered excerpts):** Every snippet centers the visually inspected defect near `d = 0 m` (`[-50, +50] m`), so center-window bias would corrupt any naive `K=3` full-route discovery claim (`P(chance hit within 5 m of 0)` over a `100 m` excerpt is non-trivial if a heuristic prefers window midpoints or speed stops!). Protocol must therefore enforce uniform-chance controls (`random / 0 m` offset baselines), standstill gating (`speed >= 1.5 m/s`), and multi-site stitched/excerpt peak-enrichment metrics (`|d_peak| <= 5 m`, AUC/contrast inside excerpt without hardcoding `d=0`).
2. **Positional & Annotation Completeness Disclaimer (`README.md`):** Authors explicitly warn *"inaccuracies in the positions can occur and that the observed defects might not be complete"*. For example, closing report p. 32–44 documents non-defect turnouts/curves exciting high ABA outside annotated spots, preventing strict "defect-free negative corridor" labeling without full-line inspection logs.
3. **Companion `16368240` Excluded from Defect Validation:** Inspected all `8` files of `16368240` (`braunschweig_port_railway_network.gpkg` = `89` edges, `41` switch-connected; `52` journeys @ `~98.5 Hz` IMU + `1 Hz` GNSS). Confirmed useful for switch-topology context only (`Tier D`, `0` defect labels).

## 5. Balanced Multi-Class Acquisition on Disk (`task-9390`)

While `Y617_3285050.h5` (`13.98 MB`) is already inspected on disk, we queued a balanced `9`-file (`3.20 GB`) multi-class subset spanning all six taxonomies plus the stitched `Y1066` 3-joint corridor (`Y27_1545050`, `X1666_175050`, `Y457_545050`, `Y1066_1475050`, `Y1066_1625050`, `Y1066_1765050`, `Y43_15050`, `Y596_4325050`, `Y42_235050`) for cross-railway empirical testing.
