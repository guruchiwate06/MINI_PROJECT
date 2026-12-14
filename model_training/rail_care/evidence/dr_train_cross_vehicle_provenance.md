# DR-Train Cross-Vehicle Provenance & Limited Header Check

- **Host:** `LAPTOP-KO8NP2UR` (RTX 5070 laptop, Windows)
- **Worktree Commit:** `37577ab996e62274657b51842ae29e6464377c50` (`research/rail-care`)
- **Reproducible Command (Read-Only):**
  ```powershell
  python model_training/rail_care/dr_train_provenance_check.py <DR_TRAIN_ROOT> --output "$env:TEMP/dr_train_provenance_check.json"
  ```
- **Checksums (SHA-256):**
  - [dr_train_provenance_check.py](../dr_train_provenance_check.py): `436b48687b22189cc2a3c5387ba771cf79a1e738c160c98f038048c911fdfd0d`
  - [dr_train_cross_vehicle_provenance.json](dr_train_cross_vehicle_provenance.json): `67ddd72dcfe3a97f46d3100a6cd04c87dc4a282c257a869d30d3af048945dba1`
- **Scope & Constraints:** Read-only SHA-256 comparison across `LRV4306/accelerometer_data` and `LRV4313/accelerometer_data` plus variable metadata inspection (`scipy.io.whosmat`) on anomalous channel `6–8` files in `LRV4306`. Variable metadata checks verify MAT header readability and `save_var` shape/dtype without decoding full time-series arrays. All raw paths, filenames, per-file hashes, and arrays stay local; previous `dr_train_inventory.json` and `dr_train_inventory_provenance.md` remain unchanged.

## Verified Aggregate Counts

1. **`LRV4306` Channel `6–8` Accelerometer Files (`749` total, exceeding documented 5 channels):**
   - **By channel:** ch6 = `249`, ch7 = `249`, ch8 = `251`.
   - **Same-filename matches in `LRV4313/accelerometer_data`:** **`749 / 749` (`100%`)** (`249` ch6, `249` ch7, `251` ch8).
   - **Dual SHA-256 verification:** **`749 / 749` exact byte-identical copies** (`0` same-name differing bytes; `0` unmatched files / unverified vehicle provenance).
   - **Limited MAT header check (`scipy.io.whosmat`):** **`749 / 749`** readable with valid `save_var` (`double`, 2D, `2,049–28,624,834` samples); **`0` unreadable**, **`0` missing `save_var`**, **`0` unexpected extra variables**.

2. **Channels `1–5` Cross-Vehicle Overlap (`LRV4306` vs. `LRV4313`):**
   - `LRV4306` has `4,751` ch `1–5` files (`950, 951, 948, 952, 950`); `LRV4313` has `3,440` ch `1–5` files (`688, 689, 689, 687, 687`).
   - **Same-filename matches & SHA-256 verification:** **`1,249`** same-name matches (`250` ch1, `251` ch2, `249` ch3, `250` ch4, `249` ch5), and **`1,249 / 1,249` (`100%`) are exact byte-identical copies** (`0` same-name differing bytes; `same_traversal_channel_pairs_tested = 1,249`, `byte_identical = 1,249`).
   - **Impact assessment:** Because `1,249` channel `1–5` files (`~251` traversals, matching the `251` ch `6–8` overlap) exist as exact byte-identical duplicates in both `LRV4306` and `LRV4313`, the archived channel `1–5` feature subset **is affected** wherever both folders are pooled or split by directory name without cross-vehicle deduplication.
