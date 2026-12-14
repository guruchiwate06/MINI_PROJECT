# DR-Train Local Inventory Provenance (Phase 1 Read-Only Check)

- **Host:** `LAPTOP-KO8NP2UR` (RTX 5070 laptop, Windows)
- **Worktree Commit:** `426bbb549ea9dfbd118b7b7835e8726f0cc11681` (`research/rail-care`)
- **Pass Identity Rule:** `Vehicle, date, sequence pair, region, direction. File serial excluded.` (all expected channels counted even when extras are present)
- **DR-Train Local Root:** `E:\DR_Train`
- **Canonical Archive (`data_files.zip`):** **Archive comparison unavailable** (`data_files.zip` is not present locally on `E:\` or `Downloads`, and was not downloaded).
- **Command Run (Read-Only):**
  ```powershell
  C:\Users\Thrill3r\Downloads\MINI_PROJECT\model_training\.venv\Scripts\python.exe `
    C:\Users\Thrill3r\Downloads\MINI_PROJECT_rail_care\model_training\rail_care\dr_train_inventory.py `
    E:\DR_Train --output "$env:TEMP\dr_train_inventory_v2_rtx5070.json"
  ```
- **Checksums (SHA-256):**
  - `dr_train_inventory.py`: `5b8fab447dec63ab45fc1bce37f2cf2ac645f9c99a460caa8873c4dc748f59f7`
  - `dr_train_inventory.json`: `340ab073b46ee87fa4e495c68bef1ed21ba912347f417012fa0dad05b0badf85`

## Verified Counts & Scope Findings

1. **`LRV4306` (`expected_channels = 5`):**
   - **Files:** `5,500` accelerometer files (`0` unrecognized, `0` duplicate keys) and `5,500` GPS files (`0` unrecognized).
   - **Traversals & GPS:** **`959`** distinct accelerometer passes (`944 / 959` complete across channels `1–5`; missing counts ch1=`9`, ch2=`8`, ch3=`11`, ch4=`7`, ch5=`9`); `5,063` distinct GPS passes with **`702`** accelerometer-to-GPS matches (`4,361` GPS-only passes).
   - **Unexpected extra channels:** **`251`** passes inside `LRV4306/accelerometer_data` carry extra channels `6–8` (`observed_channels_by_number`: ch1=`950`, ch2=`951`, ch3=`948`, ch4=`952`, ch5=`950`, **ch6=`249`**, **ch7=`249`**, **ch8=`251`**).

2. **`LRV4313` (`expected_channels = 8`):**
   - **Files:** `5,500` accelerometer files (`0` unrecognized) and `1,456` recognized GPS files (`unrecognized_files.gps_data = 3`: accelerometer files `5000_20160114_2_2_6_1_8.mat`, `9016_20160407_7_1_4_1_8.mat`, `9017_20160407_7_1_4_2_1.mat` located in `gps_data/`).
   - **Traversals & GPS:** **`692`** distinct accelerometer passes (`684 / 692` complete across all `8` channels); `1,399` distinct GPS passes with **`692 / 692` (`100%`)** accelerometer-to-GPS matches (`707` GPS-only passes).
   - **Channel `6–8` coverage:** **`686 / 692`** ch6 (`6` missing), **`686 / 692`** ch7 (`6` missing), and **`688 / 692`** ch8 (`4` missing); overall `observed_channels_by_number` is ch1=`688`, ch2=`689`, ch3=`689`, ch4=`687`, ch5=`687`, ch6=`686`, ch7=`686`, ch8=`688`.

3. **Region 4 Layout & Maintenance Crosswalk:**
   - Although Region 4 has **`63`** `LRV4306` passes (`58` with GPS, `63` ch1–5 complete) and **`19`** `LRV4313` passes (`19` with GPS, `18` ch1–8 complete), **Region 4 has no verified layout or maintenance crosswalk in `E:\DR_Train`**: `E:\DR_Train\ground_truth_rail_layout_GPS\` contains only the `14` inbound/outbound CSVs for Regions `1, 2, 3, 5, 6, 7, 8` (no `region4_*.csv`), and `E:\DR_Train\audit_results\feasibility_table_final.csv` / `per_location_feasibility.csv` map maintenance episodes only to Regions `{2, 3, 5, 6, 8}`.
