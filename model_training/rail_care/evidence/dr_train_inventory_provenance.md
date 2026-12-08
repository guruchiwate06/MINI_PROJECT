# DR-Train Local Inventory Provenance (Phase 1 Read-Only Check)

- **Host:** `LAPTOP-KO8NP2UR` (RTX 5070 laptop, Windows)
- **Worktree Commit:** `44656461c5a1d4bd1932eaaa5df003c9b2e2e454` (`research/rail-care`)
- **DR-Train Local Root:** `E:\DR_Train`
- **Canonical Archive (`data_files.zip`):** **Archive comparison unavailable** (`data_files.zip` is not present locally on `E:\` or `Downloads`, and was not downloaded).
- **Command Run (Read-Only):**
  ```powershell
  C:\Users\Thrill3r\Downloads\MINI_PROJECT\model_training\.venv\Scripts\python.exe `
    C:\Users\Thrill3r\Downloads\MINI_PROJECT_rail_care\model_training\rail_care\dr_train_inventory.py `
    E:\DR_Train --output "$env:TEMP\dr_train_inventory_rtx5070.json"
  ```
- **Checksums (SHA-256):**
  - `dr_train_inventory.py`: `10492226fdd1661de32e5806bd42d24a8fa6125bcdd79b4954da21fc9a197465`
  - `dr_train_inventory.json`: `23a874fc79536e86da419298a30403bed503bcd87f02422c54cb3c826295ad6d`

## Summary & Scope Notes

1. **`dr_train_inventory.py` Output (Verbatim Filename Keys):**
   - **`LRV4306`** (`expected_channels = 5`): `5,500` accelerometer files, `5,500` GPS files, `0` unrecognized files, `0` duplicates. Because `dr_train_inventory.py`'s regex includes the leading per-file serial (`(\d+)_...`), it reports `passes = 5,500`, `complete_channel_passes = 0`, `passes_with_gps = 0`, `gps_only_passes = 5,500`, and `unexpected_channel_passes = 749` (channels `6`: `249`, `7`: `249`, `8`: `251` stored in `LRV4306/accelerometer_data`).
   - **`LRV4313`** (`expected_channels = 8`): `5,500` accelerometer files (`688` ch1, `689` ch2, `689` ch3, `687` ch4, `687` ch5, `686` ch6, `686` ch7, `688` ch8), `1,456` recognized GPS files (`+3` non-GPS `.mat` accelerometer files inside `gps_data/`: `5000_20160114_2_2_6_1_8.mat`, `9016_20160407_7_1_4_1_8.mat`, `9017_20160407_7_1_4_2_1.mat`). Under the per-file serial key, `passes = 5,500`, `complete_channel_passes = 0`, `passes_with_gps = 688`, `gps_only_passes = 768`.

2. **True Physical Traversal Grouping (Ignoring Per-File Leading Serial, Key = `(YYYYMMDD, seq_a, seq_b, region, dir)`):**
   - **`LRV4306`:** `959` distinct accelerometer passes (`696` complete 5-ch `[1..5]`; `248` complete 8-ch `[1..8]`, plus `1` `[4..8]` and `2` `[8]`, totaling `251` passes carrying channels `6–8` with cross-listed filenames such as `10000_20160421_1_2_6_1_8.mat`), overlapping `702 / 959` with `5,063` distinct GPS passes (`257` acc-only).
   - **`LRV4313`:** `692` distinct accelerometer passes, **all `692 / 692` matched to GPS** (`1,399` distinct GPS passes, `707` GPS-only). For channels `6–8`: **`684 / 692`** passes have complete channels `1–8`, **`688 / 692`** have at least one channel in `6–8` (`686` ch6, `686` ch7, `688` ch8), while `4` lack `6–8` (`3` `[1,2,3]`, `1` `[1..5]`).

3. **Region 4 Layout & Maintenance Crosswalk:**
   - **No verified layout or maintenance crosswalk exists for Region 4 in this local copy.** `E:\DR_Train\ground_truth_rail_layout_GPS\` contains only `14` inbound/outbound CSVs covering Regions `1, 2, 3, 5, 6, 7, 8` (no `region4_*.csv`), and `E:\DR_Train\audit_results\feasibility_table_final.csv` / `per_location_feasibility.csv` map maintenance episodes only to Regions `{2, 3, 5, 6, 8}` (`0` rows for Region 4 despite `330` `LRV4306` and `147` `LRV4313` accelerometer files carrying region `4`).
