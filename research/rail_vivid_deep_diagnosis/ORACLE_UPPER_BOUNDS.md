# Nondeployable Oracle Upper Bounds Analysis (Phase F)

> [!WARNING]
> **STRICT NONDEPLOYABLE DIAGNOSTIC DISCLOSURE:** Columns marked **ORACLE (NONDEPLOYABLE)** use true held-out evaluation site coordinates (`sites.csv`) at selection or reranking time strictly to establish **upper bounds on missed-opportunity attribution**. No oracle rule may ever be deployed, selected as an operational detector, or cited as deployable benchmark performance.

Source evidence: [oracle_upper_bounds.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/oracle_upper_bounds.csv) and [site_grid_geometry.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/site_grid_geometry.csv).

---

## 1. Full Pipeline Stage Funnel (`5.0 m` Grid, `origin = 0.0`, `1` Pass, `K=3`, `tolerance = 5.0 m`)

| Arm (Held-Out `test_exposed`, `81` Opps) | Stage 0: `5 m` Grid Support Oracle `[NONDEPLOYABLE]` | Stage 1: Raw Score `> 0` Within `5 m` | Stage 2: Strict Local Peak Within `5 m` | Stage 3a: Oracle Rerank Top-10 Peaks `[NONDEPLOYABLE]` | Stage 3b: Oracle Rerank Top-5 Peaks `[NONDEPLOYABLE]` | Stage 4: Top-3 Bins Without `20 m` NMS | Stage 5: **Actual Deployable Greedy `K=3` (`tol=5m`)** | Stage 5b: **Actual Deployable Exact `K=3` (`tol=5m`)** | Stage 6a: Oracle Match `tol=10 m` `[NONDEPLOYABLE]` | Stage 6b: Oracle Match `tol=15 m` `[NONDEPLOYABLE]` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`rf18_lts`** (`local_then_smooth`) | `81/81` (`100%`) | `81/81` | `61/81` (`75.3%`) | **`65/81`** (`80.2%`) | **`61/81`** (`75.3%`) | `22/81` | **`47/81`** (`58.0%`) | `47/81` | `48/81` | `51/81` |
| **`blend25_lts`** (`rf18 + 25% narrow_e8`) | `81/81` | `81/81` | **`64/81`** (`79.0%`) | **`68/81`** (`84.0%`) | **`65/81`** (`80.2%`) | `18/81` | `44/81` (`54.3%`) | `44/81` | `45/81` | `50/81` |
| **`archive_lts`** (`rf66 + old TCN`) | `81/81` | `81/81` | `62/81` (`76.5%`) | `64/81` (`79.0%`) | `62/81` (`76.5%`) | `23/81` | `44/81` (`54.3%`) | `44/81` | `49/81` | **`55/81`** |
| **`rf18_local_mean`** (no smoothing) | `81/81` | `81/81` | `55/81` (`67.9%`) | `45/81` | `43/81` | `17/81` | `33/81` (`40.7%`) | `33/81` | `45/81` | `49/81` |
| **`rf18_mean`** (raw `5 m` bin mean) | `81/81` | `81/81` | `60/81` (`74.1%`) | `47/81` | `45/81` | `14/81` | `31/81` (`38.3%`) | `31/81` | `42/81` | `46/81` |
| **`archive_full`** (`TRACK-OT++ v1`) | `81/81` | `81/81` | `22/81` | `17/81` | `11/81` | `5/81` | `10/81` (`12.3%`) | `14/81` | `28/81` | `38/81` |

### Development Split Reference (`validation_dev`, `27` Opps, `K=3`, `tol=5m`)
| Arm (`validation_dev`, `27` Opps) | Stage 0 Oracle | Stage 2 Local Peak | Stage 3b Oracle Top-5 Peaks | Stage 4 No-NMS | Stage 5 Greedy | Stage 5b Exact | Stage 6 Oracle `tol=15m` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`rf18_lts`** | `27/27` | `27/27` | `27/27` | `19/27` | **`27/27`** | **`17/27`** (`-10` plateau shoulder splits!) | `27/27` |
| **`blend25_lts`** | `27/27` | `27/27` | `27/27` | `20/27` | **`27/27`** | `18/27` | `27/27` |
| **`rf18_mean`** | `27/27` | `20/27` | `20/27` | `14/27` | `20/27` | `22/27` | `27/27` |

---

## 2. Diagnostic Loss Bounds Revealed by Oracle Stratification

1. **Corridor Coverage Ceiling (`Stage 0 = 81/81`):** On `grid_m = 5.0`, **zero** test opportunities are unrecoverable due to spatial coverage or `20 m` target collisions (all sites in a given test fold are >100 m apart). Every missing hit among the `34/81` missed by `rf18_lts` is a combined scoring, smoothing, discretization, or ranking failure.
2. **Smoothing vs. Local-Peak Bottleneck (`Stage 0 -> Stage 2`: `-20` for `rf18_lts`, `-17` for `blend25_lts`):** Nearly **one-quarter of all test opportunities (`17–20 / 81`) lack ANY strict local peak (`s[i] >= neighbors`) inside `±5 m` after `local_then_smooth`!** Crucially, notice `blend25_lts` preserves **more** local peaks inside `5 m` (`64/81` vs `rf18_lts`'s `61/81`, and `68/81` vs `65/81` inside Top-10 Peaks) — proving `blend25_narrow`'s drop (`47 -> 44`) is primarily a **Top-3 ranking / dilution loss**, NOT absence of local peaks!
3. **Top-3 Workload / Ranking Loss (`Stage 3b -> Stage 5`):**
   - On `rf18_lts`, **`14` recoverable hits (`61 -> 47/81`)** sit at **Peak Ranks 4–5**, and **`18` hits (`65 -> 47/81`)** sit inside **Peak Ranks 4–10**!
   - On `blend25_lts`, **`21` recoverable hits (`65 -> 44/81`)** sit at **Peak Ranks 4–5**, and **`24` hits (`68 -> 44/81`)** sit inside **Peak Ranks 4–10**!
4. **Why Unconstrained `Top-3` (`Stage 4`) Collapses (`22/81`):** Without `> 20 m` spacing (`NMS`), `local_then_smooth` spends all `3` referrals on **neighboring bins around a single site plateau** (`Sites 3` or `5`). Hence the `> 20 m` spacing constraint adds **`+25` hits (`22 -> 47/81`)** immediately.
5. **Fixed-Referral Near-Miss Bounds (`Stage 6`):** Relaxing matching radius *with fixed `rf18` referrals* (`tol = 5 -> 10 -> 15 m`) yields only `47 -> 48 -> 51/81` (`+4` hits), whereas on `archive_lts` it jumps `44 -> 49 -> 55/81` (`+11` hits)! This proves `archive_lts` frequently places peaks `5–15 m` off the pinned coordinate (`Sites 7, 9`), whereas `rf18`'s misses are mostly competing clutter elsewhere on the corridor (`Stage 3` `47 -> 65/81`) rather than `6–15 m` near misses.
