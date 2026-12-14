# Remaining Failure Taxonomy of the `50/81` Reference (`CPRR_REFERENCE_50`) (Phase B)

## 1. Executive Summary
- Across `81` primary test opportunities (`50` hits, **`31` remaining misses**), the failure distribution changes sharply relative to the earlier `47/81` discrete RF pipeline:
  - **Rank `4–5` NMS Near-Misses Account for `13/31` (`41.9%`) of ALL Remaining Misses:** Every single miss on **Site 5 (`5/5`, median score margin = `-0.0143`!)**, **Site 4 (`3/3`, margin = `-0.0215`)**, and **Site 9 (`1/1`, margin = `-0.0562`)**, plus **`4/7`** misses on **Site 7** already have a clean continuous NMS peak inside `±5 m` at **Ranks 4 or 5**!
  - **Remaining `18/31` Misses Concentrating on Joints (`Sites 1, 2, 6, 7, 8`):** **`6`** misses are blocked by `> 20 m` NMS suppression (`Site 1: 3`, `Site 2: 3`); **`6`** misses reflect `±10 m` boxcar smoothing suppression (counterfactually recovered at `box5` or unsmoothed `box0`: `Sites 1, 4, 7`); **`16`** misses sit at NMS Rank `> 10` or fail to form a local maximum inside `±5 m` on `cont_box10` (`Sites 1, 2, 6, 7, 8`).

---

## 2. Complete Per-Site Breakdown of the `31` Remaining Misses

Source evidence: [phase_b_remaining_taxonomy.csv](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_cprr/research/continuous_physics_referral_ranking/evidence/phase_b_remaining_taxonomy.csv). *(Overlapping counterfactual counts are reported transparently without forcing mutually exclusive labels.)*

| Site ID | Fold | Feature | Hits `50/81` | **Misses (`n=31`)** | vs. `47/81` | Misses w/ `rms>=1.05` | Misses w/ NMS Peak `<=5m` | **In NMS Rank `4–5`** | In NMS Rank `6–10` | NMS Rank `>10` / None | **Blocked by `20 m` NMS** | Suppressed by `box10` | Recovered `@box5` / `@tol10` | Recovered `@K=5` | Median NMS Rank | Mean Margin to `R3` | Mean Nearest Peak Err (`m`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1** | `1` | Joints | `4/9` | **`5`** | `+1` | `1` | `1` | `0` | `0` | `4` | **`3`** | `1` | `1` / `2` | `2` | `>10` | `-0.271` | `7.31` |
| **2** | `1` | Joints | `4/9` | **`5`** | `0` | `3` | `0` | `0` | `0` | `5` | **`3`** | `0` | `0` / `0` | `0` | `>10` | `-0.324` | `5.78` |
| **3** | `1` | Joints | **`9/9`** | **`0`** | `0` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` |
| **4** | `2` | Divergence | `6/9` | **`3`** | `+1` | `2` | **`3`** | **`3`** | `0` | `0` | `0` | **`2`** | **`2`** / `0` | **`3`** | **`4.0`** | **`-0.0215`** | `0.42` |
| **5** | `2` | Convergence | `4/9` | **`5`** | `-3` | `2` | **`5`** | **`5`** | `0` | `0` | `0` | `0` | `0` / `0` | **`5`** | **`5.0`** | **`-0.0143`** | `1.45` |
| **6** | `2` | Joints | `7/9` | **`2`** | `+3` | `2` | `0` | `0` | `0` | `2` | `0` | `0` | `0` / `0` | `0` | `>10` | `-0.496` | `5.57` |
| **7** | `3` | Joints | `2/9` | **`7`** | `-4` | `4` | **`4`** | **`4`** | `0` | `3` | `0` | **`2`** | `0` / `0` | **`4`** | **`4.0`** | `-0.171` | `2.64` |
| **8** | `3` | Joints | `6/9` | **`3`** | `+3` | `3` | `1` | `0` | `1` | `2` | `0` | `0` | `0` / `0` | `0` | `>10` | `-0.290` | `1.70` |
| **9** | `3` | Joints | `8/9` | **`1`** | `+2` | `0` | **`1`** | **`1`** | `0` | `0` | `0` | `0` | `0` / `0` | **`1`** | **`4.0`** | `-0.0562` | `1.26` |
| **Total** | — | — | **`50/81`** | **`31`** | **`+3`** | **`17`** | **`15`** | **`13`** | **`1`** | **`16`** | **`6`** | **`5`** | `3` / `2` | **`15`** | — | — | — |

---

## 3. Two Distinct Opportunity Regimes for CPRR

1. **Regime I — Pure Ranking Opportunities (`13/31` misses + `1` in Rank `6–10` = `14` directly rerankable candidates):**
   Sites **`4` (`3` misses, margin `-0.022`, peak error `0.42 m`)**, **`5` (`5` misses, margin `-0.014`, peak error `1.45 m`)**, **`7` (`4` misses, rank `4`)**, and **`9` (`1` miss, rank `4`)** sit directly beneath unlabeled corridor background peaks by tiny probability margins (`0.014–0.056`)! Notably, `rf18` (`discrete`) had originally hit `Site 5 (7/9)` and `Site 7 (6/9)` before `cont_box10` broadened background peaks elsewhere. A candidate-level ranker (`Phase D`) that distinguishes genuine turnouts/joints from background clutter in Ranks `1–5` directly targets these `13–14` misses.
2. **Regime II — Candidate Morphology / Smoothing Suppression & Spacing Conflicts (`17/31` misses):**
   - **Spatial scale mismatch (`Sites 1, 4, 7`):** `5` missed opportunities only fail under `±10 m` box smoothing (`Site 4: 2/3` recovered immediately at `box5`, `Site 1: 1/5` at `box5`, `Site 7: 2/7` at unsmoothed `r=0`!) — justifying **Phase E (Adaptive Peak-Preserving Scales)**.
   - **Nearby spacing blockage (`Sites 1, 2`):** `6` misses (`3` each on Sites `1` and `2`) fail because a stronger ridge at `6–18 m` triggers `> 20 m` NMS (`miss_mean_nearest_pk_err_m = 7.31 m` on Site `1` and `5.78 m` on Site `2`), pushing peak candidates just outside the `5.0 m` evaluation gate (`Site 6` similarly has `5.57 m` displacement).
