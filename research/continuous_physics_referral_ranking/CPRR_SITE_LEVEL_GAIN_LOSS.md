# CPRR Per-Site Gain/Loss & LOSO Sensitivity (`Phase K`)

Sources: [`evidence/frozen_cprr_by_site.csv`](evidence/frozen_cprr_by_site.csv), [`evidence/frozen_cprr_loso.csv`](evidence/frozen_cprr_loso.csv)

## 1. Physical Site Recovery Breakdown (`Hits / 9 Opportunities per Site`)

| Arm | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Total (`/81`) | Net Gain/Loss Sites vs Ref50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`CPRR-0_ref50`** | 5 | 3 | **9** | 6 | 4 | 7 | 2 | 6 | **8** | **50/81** | Reference (`0`) |
| **`CPRR-1_c25`** | 5 | 3 | **9** | 6 | 4 | 7 | 2 | 6 | **8** | **50/81** | `0` (`MAE -0.124 m` across S3/S4/S6/S8) |
| **`CPRR-2_adaptive`** | 4 (-1) | 3 | **9** | **7 (+1)** | 3 (-1) | 7 | 2 | 6 | 7 (-1) | 48/81 (-2) | `+1` (`S4`) / `-3` (`S1, S5, S9`) |
| **`CPRR-3b_res25_hgb_phys42`** | 2 (-3) | 3 | **9** | 6 | **6 (+2)** | 6 (-1) | **4 (+2)** | 4 (-2) | 5 (-3) | 45/81 (-5) | `+4` (`S5, S7`) / `-9` (`S1, S6, S8, S9`) |
| **`CPRR-3f_res25_hgb_morph_det` (Locked)** | 4 (-1) | 2 (-1) | **9** | 6 | 4 | 7 | 2 | 6 | 7 (-1) | 47/81 (-3) | `0` gains / `-3` (`S1, S2, S9`) |
| **`CPRR-4c_c25_adaptive_res25_hgb`** | 3 (-2) | 3 | **9** | **8 (+2)** | 4 | **9 (+2)** | **4 (+2)** | 4 (-2) | 3 (-5) | 47/81 (-3) | **`+6` (`S4, S6, S7`)** / `-9` (`S1, S8, S9`) |
| **`CPRR-5_c25_adaptive_res25_hgb_tcn`** | 3 (-2) | 2 (-1) | **9** | **8 (+2)** | 4 | **9 (+2)** | **4 (+2)** | 4 (-2) | 3 (-5) | 46/81 (-4) | `-1` worse than `CPRR-4c` on `S2` |
| **`CPRR-6_c25_adaptive_res25_logreg`** | 5 | 3 | **9** | 6 | 4 | 7 | **3 (+1)** | 5 (-1) | 4 (-4) | 46/81 (-4) | `+1` (`S7`) / `-5` (`S8, S9`) |

## 2. Leave-One-Site-Out (`LOSO`) Range Against `CPRR_REFERENCE_50` (`72` Remaining Opps per Split)

| Arm | Min LOSO Delta | Max LOSO Delta | Non-Negative Splits (`/9`) | Interpretation |
|---|---:|---:|---:|---|
| **`CPRR-1_c25`** | `0` | `0` | **9 / 9** | Exact zero-regression geometric refinement across every single site exclusion |
| **`CPRR-2_adaptive`** | `-3` | `-1` | 0 / 9 | Adaptive box5 gain on S4 (`+1`) outweighed by S1/S5/S9 (`-1` each) |
| **`CPRR-3b_res25_hgb_phys42`** | `-7` | `-2` | 0 / 9 | S5/S7 breakthroughs (`+4`) masked by broad-site regressions (`-9`) |
| **`CPRR-3f_res25_hgb_morph_det`** | `-3` | `-2` | 0 / 9 | Mild uniform `-1` on S1/S2/S9 prevents Site-9 collapse (`47/81`) |
| **`CPRR-4c_c25_adaptive_res25_hgb`** | `-5` | **`+2`** | **1 / 9** (`leave S9 out`) | **Reaches `44/72` (`+2` above `ref50`'s `42/72`) whenever Site 9 is omitted; dominated by S9 sensitivity (`-5`)** |
| **`CPRR-5_c25_adaptive_res25_hgb_tcn`** | `-6` | **`+1`** | 1 / 9 | Worse than `4c` in every single split |
| **`CPRR-6_c25_adaptive_res25_logreg`** | `-5` | `0` | 1 / 9 | Ties at `0` when S9 is left out (`42/72`), never positive |

## 3. Forensic Insight Into Site-Level Tradeoffs

Why do `CPRR-3b` (`S5: 4->6, S7: 2->4`) and `CPRR-4c` (`S4: 6->8, S6: 7->9, S7: 2->4`) dramatically solve the historically hardest low-recall corridor sites (`S4, S5, S6, S7`), yet lose ground on `S1, S8, S9`?
- Sites `4`, `5`, `6`, `7` manifest sharp structural impulses or narrower `narrow_to_broad` peaks ranked #4–#5 by `det_soft_box10` (`Phase B` confirmed `12/13` rank-4/5 misses sat on `S4, S5, S7, S9`).
- Site `9` (`Fold 3`) exhibits broader, lower-contrast vibration signatures whose competing track background peaks (`within Fold 3`) happen to score higher on candidate morphology features when the tree is fitted only on Folds `1` and `2` (`6` training sites)! Because `n_eff <= 9`, Fold `3` (Sites `7, 8, 9`) and Site `1` sit at opposite tails of the peak-width vs smoothness spectrum.
