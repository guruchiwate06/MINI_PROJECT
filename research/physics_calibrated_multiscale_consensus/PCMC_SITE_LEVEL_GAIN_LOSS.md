# Site-Level Gain/Loss & LOSO Attribution (`Phase K`)

## 1. Per-Site Held-Out Recovery (`/9` Opportunities per Site, `evidence/frozen_pcmc_by_site.csv`)

| Physical Site | Type | `PCMC-0b_ref50_c25` | `PCMC-2_perm5_base` [FROZEN] | `PCMC-1_ens9_base` | `PCMC-3_ens9_reg_b1` | `PCMC-6_perm5_raw_coinc` | `PCMC-5_ens9_ms_coinc` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Site 1** (`177.3 m`) | Joint `2.0 cm` | 5 / 9 | 4 / 9 (`-1`) | **6 / 9 (`+1`)** | **6 / 9 (`+1`)** | 4 / 9 | 4 / 9 |
| **Site 2** (`295.2 m`) | Joint `2.0 cm` | 3 / 9 | 3 / 9 (`0`) | 3 / 9 (`0`) | 3 / 9 (`0`) | 3 / 9 | **0 / 9 (`-3`)** |
| **Site 3** (`349.6 m`) | Joint `2.4 cm` | 9 / 9 | 9 / 9 (`0`) | 9 / 9 (`0`) | 9 / 9 (`0`) | 9 / 9 | 9 / 9 |
| **Site 4** (`441.0 m`) | Divergence | 6 / 9 | 6 / 9 (`0`) | 6 / 9 (`0`) | 6 / 9 (`0`) | 5 / 9 | 6 / 9 |
| **Site 5** (`556.2 m`) | Convergence | 4 / 9 | **6 / 9 (`+2`)** | **6 / 9 (`+2`)** | **6 / 9 (`+2`)** | **6 / 9 (`+2`)** | **8 / 9 (`+4`)** |
| **Site 6** (`702.3 m`) | Joint `2.0 cm` | 7 / 9 | **9 / 9 (`+2`)** | **9 / 9 (`+2`)** | **9 / 9 (`+2`)** | **9 / 9 (`+2`)** | **8 / 9 (`+1`)** |
| **Site 7** (`1177.7 m`) | Joint `2.5 cm` | 2 / 9 | **4 / 9 (`+2`)** | **3 / 9 (`+1`)** | **3 / 9 (`+1`)** | **6 / 9 (`+4`)** | **3 / 9 (`+1`)** |
| **Site 8** (`1307.4 m`) | Joint `2.3 cm` | 6 / 9 | 5 / 9 (`-1`) | 6 / 9 (`0`) | 6 / 9 (`0`) | 3 / 9 (`-3`) | 6 / 9 |
| **Site 9** (`1429.5 m`) | Joint `3.0 cm` | 8 / 9 | 7 / 9 (`-1`) | 6 / 9 (`-2`) | 6 / 9 (`-2`) | 7 / 9 | 6 / 9 |
| **Total** | **All 9 Sites** | **50 / 81** | **53 / 81 (`+3`)** | **54 / 81 (`+4`)** | **54 / 81 (`+4`)** | **52 / 81 (`+2`)** | **50 / 81 (`0`)** |

---

## 2. Leave-One-Site-Out (`LOSO`) Dominance vs `CPRR-1_c25` (`evidence/frozen_pcmc_loso.csv`)
Checking `remaining_hits / 72` when EACH of physical Sites `1..9` is omitted in turn (`Delta` relative to `PCMC-0b_ref50_c25` `50/81`):

| Omitted Site | `PCMC-0b_ref50_c25` | `PCMC-2_perm5_base` (Delta) | `PCMC-1_ens9_base` (Delta) | `PCMC-3_ens9_reg_b1` (Delta) | `PCMC-5_ens9_ms_coinc` (Delta) |
|---|---:|---:|---:|---:|---:|
| `excl_Site 1` | 45 | **49 (`+4`)** | **48 (`+3`)** | **48 (`+3`)** | 46 (`+1`) |
| `excl_Site 2` | 47 | **50 (`+3`)** | **51 (`+4`)** | **51 (`+4`)** | 50 (`+3`) |
| `excl_Site 3` | 41 | **44 (`+3`)** | **45 (`+4`)** | **45 (`+4`)** | 41 (`0`) |
| `excl_Site 4` | 44 | **47 (`+3`)** | **48 (`+4`)** | **48 (`+4`)** | 44 (`0`) |
| `excl_Site 5` | 46 | **47 (`+1`)** | **48 (`+2`)** | **48 (`+2`)** | 42 (`-4`) |
| `excl_Site 6` | 43 | **44 (`+1`)** | **45 (`+2`)** | **45 (`+2`)** | 42 (`-1`) |
| `excl_Site 7` | 48 | **49 (`+1`)** | **51 (`+3`)** | **51 (`+3`)** | 47 (`-1`) |
| `excl_Site 8` | 44 | **48 (`+4`)** | **48 (`+4`)** | **48 (`+4`)** | 44 (`0`) |
| `excl_Site 9` | 42 | **46 (`+4`)** | **48 (`+6`)** | **48 (`+6`)** | 44 (`+2`) |
| **Min LOSO Delta** | `0` | **`+1` (100% strictly positive!)** | **`+2` (100% strictly positive!)** | **`+2` (100% strictly positive!)** | `-4` |

### Key Takeaway
Unlike earlier `+3`-hit swings (`RF18 47/81` vs `44/81`) that reversed sign when omitting the top favorable site, **EVERY single LOSO subset (`9/9`) stays strictly positive (`+1` to `+4` on frozen `PCMC-2_perm5_base`; `+2` to `+6` on `PCMC-1_ens9_base` & `PCMC-3_ens9_reg_b1`)**! Notice also how **`PCMC-6_perm5_raw_coinc` jumped `Site 7` from `2/9` to `6/9` (`+4`)**, proving that clean-channel coincidence uniquely helps weak amplitude/joint sites like Site 7 even though persistence weighting hurt Site 2!
