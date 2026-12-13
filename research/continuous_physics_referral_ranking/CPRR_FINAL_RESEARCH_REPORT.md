# CPRR Final Research Report: Verdict & Direct Scientific Answers (`Phases A–P`)

## Executive Verdict

- **Formal Campaign Outcome:** **Verdict B / C — Null Primary Single-Pass Operational Gain Above `50/81` (`CPRR-3f = 47/81`, `CPRR-1_c25 = 50/81`) With Conditional Precision & Multi-Pass Gains (`MAE 2.575 -> 2.232 m`, `K=5: 63 -> 65/81`, `2-Pass: 56 -> 57/81`)**
- **Exact Evidence Summary:**
  1. **Phase A–B Reproduction & Audit:** Reproduced `CPRR_REFERENCE_50` bit-for-bit (`50/81` greedy, `48/81` exact on full grid, `56/81` 2-pass, `0` origin swing, `[0, +7]` LOSO over `rf18_lts`), discovered column-order PRNG split sensitivity (`50 -> 45/81`), and showed `13/31` (`41.9%`) of remaining misses sit directly in **NMS Ranks 4–5** (`63/81` top-5 oracle; `81/81` multiscale un-suppressed oracle — strictly **NONDEPLOYABLE**).
  2. **Phase C–J Strictly Disjoint Development (`585` inner OOF opps + `27` outer val):** Built a `42`-feature zero-leakage TCN-free candidate representation evaluated under strict complement `(3 - k)` OOF cross-fitting (zero shared runs AND zero shared sites). Stand-alone rankers collapsed calibration (`129–227/585`), **while morphology-gated scaling (`280/585`), centroiding (`val K=3 exact 23 -> 27/27`), and shallow residual HGB (`CPRR-3f_res25_hgb_morph_det`) reached `283/585 (+7)`**, raising fast-speed recall (`0.4626 -> 0.4808`) and winning the pre-registered DEV selection gate. Meanwhile, adding repaired TCN features hurt *every* tested candidate ranker (`-1, -6, -1` on OOF; `-3` vs `4c`).
  3. **Phase K Single Locked Retrospective Replay (`81` test opps):** Zero candidate-level learned arm surpassed `CPRR_REFERENCE_50`'s `50/81` on the primary `1-pass K=3 tol<=5 m` endpoint. Pre-locked `CPRR-3f` scored **`47/81` (`-3`, `LOSO = [-3, -2]`)**. **`CPRR-1_c25` (`±2.5 m` centroiding only)** matched **`50/81`** while improving localization MAE (`2.575 -> 2.451 m`), `K=1` MAE (`2.513 -> 2.303 m`), and `K=5` recovery (`63 -> 65/81`). Ablation **`CPRR-4c`** dramatically raised historically weakest sites **`S4 (6->8/9)`, `S6 (7->9/9)`, `S7 (2->4/9)` (`+6` total)**, hit best MAE (`2.232 m`), beat ref50 on **`tol<=10m` (`53 vs 52/81`)** and **`2-pass` (`57 vs 56/81`)**, yet dropped `-5` on `Site 9` (`8 -> 3/9`), leaving single-pass primary net `-3` (`47/81`).

---

## Direct Answers to Core Scientific Questions (`1–13`)

### 1. Does `CPRR_REFERENCE_50` (`50/81`) reproduce cleanly across primary, tolerant, multi-pass, origin-sweep, and LOSO checks?
**Yes — bit-for-bit.** Reproduced in [`BASELINE_50_REPRODUCTION.md`](BASELINE_50_REPRODUCTION.md) and [`evidence/phase_a_reproduction.csv`](evidence/phase_a_reproduction.csv): `50/81` greedy (`48/81` exact on full grid, `50/81` exact on candidate pool scaffold), `52/81` at `tol=10m`, `55/81` at `tol=15m`, `56/81` on 2-pass consensus, `50..50/81` (`0` swing) across origins `{0.0, 1.0, 2.0, 2.5, 3.5} m`, `LOSO vs rf18_lts = [0, +7]` (`9/9` non-negative), `outer_val K=1 = 21/27`, `K=3 = 27/27`, `OOF K=3 = 274/585`. Column ordering (`ROBUST18_COLS_ORDERED`) must remain exact (`50 -> 45/81` otherwise).

### 2. Where do the remaining `31` misses of `50/81` actually reside?
In [`REMAINING_FAILURE_TAXONOMY.md`](REMAINING_FAILURE_TAXONOMY.md): **`13/31` (`41.9%`) sit directly at greedy NMS Ranks 4–5 within `±5.0 m`** (`Site 5: 5/5` rank 5 margin `-0.0143`, `Site 4: 3/3` rank 4 margin `-0.0215`, `Site 9: 1/1` rank 4 margin `-0.0562`, `Site 7: 4/7` rank 4 margin `-0.171`). Another **`1` (`Site 8`)** sits at Rank `6–10`, **`6` (`Sites 1, 2`)** are blocked by `>20 m` NMS from adjacent peaks (`6–18 m`), and **`5`** are smoothed away by `±10 m` box averaging (`3` immediately recover at `box5`).

### 3. What is the true oracle upper bound in continuous candidate pools?
In [`CANDIDATE_ORACLE_HEADROOM.md`](CANDIDATE_ORACLE_HEADROOM.md) *(strictly **NONDEPLOYABLE ORACLE**)*:
- Greedy `box10` NMS Top-5: **`63/81` (`+13`)**; Top-10 / all NMS: **`64/81` (`+14`)**.
- All un-suppressed `box10` local maxima: **`74/81` (`+24`)**.
- Multiscale `box0 ∪ box5 ∪ box10` raw local maxima: **`81/81` (`+31`, 100%)**.
Notice `CPRR` ranks candidates *before* NMS, meaning an ideal ranker could reach `64–74/81` inside `box10`, or `81/81` across multiscale peaks—proving the remaining gap is **NOT vibration-signal absence**, but **ranking & scale competition under `n <= 9` physical supervision**.

### 4. Does candidate-level feature extraction & ranking beat fixed-window classification under strictly zero-leakage evaluation?
- **On strictly disjoint DEV (`585` inner OOF opps): YES (`276 -> 283/585, +7`)** when paired as a conservative residual update (`alpha = 0.25`) on `det_soft_box10` (`CPRR-3f_res25_hgb_morph_det`). Stand-alone nonlearned controls (`129–261/585`) and stand-alone learned rankers (`170–227/585`) both failed (`phase_d_ranking_dev.csv`).
- **On locked retrospective test (`81` opps): NO on single-pass `K=3 tol<=5m` (`47/81` vs `50/81`)**. Learned candidate split thresholds from `6` outer-train sites (`2` folds) failed to generalize uniformly to held-out `Site 9` (`Fold 3`), turning a `+7/585` DEV advantage into `-3/81` on primary test.

### 5. Which candidate features/groups actually carry useful generalizable evidence vs nuisance/harmful drift?
In [`PHYSICS_NUISANCE_REJECTION.md`](PHYSICS_NUISANCE_REJECTION.md) & [`CPRR_ABLATION_RESULTS.md`](CPRR_ABLATION_RESULTS.md):
- Pruning raw channel amplitude noise cleanly down to **morphology + non-TCN detector features (`21` cols, `CPRR-3f`)** gave the strongest disjoint DEV OOF (`283/585`) and tightest fold stability on test (`15/17/15` across Folds 1/2/3).
- Full physics annulus & channel ratios (`CPRR-4c`) specifically solved weak physical sites **`S4 (8/9), S6 (9/9), S7 (4/9)`** and achieved the lowest MAE (`2.232 m`) and highest 2-pass consensus (`57/81`), but carried unstable fold-level bias against `S9`.
- **Causal streaming subset (`stream39`)** held `281/585` OOF with sub-`10 ms` deployable cost.

### 6. Does morphology-adaptive spatial smoothing / sub-grid refinement outperform fixed `±10 m` box smoothing?
- **`±2.5 m` bounded centroid refinement (`CPRR-1_c25`):** **Unconditionally beneficial.** Tied `50/81` primary, improved `val K=3 exact (23 -> 27/27)`, `OOF K=3 (276 -> 277)`, test `K=1 MAE (2.513 -> 2.303 m)`, test `K=3 MAE (2.575 -> 2.451 m)`, and test **`K=5 (63 -> 65/81, +2)`** with zero regressions across all 9 LOSO sites!
- **Morphology-gated `box5/box10` blending (`CPRR-2_adaptive`):** Improved DEV OOF (`276 -> 280/585`) and test `Site 4 (6 -> 7/9)` + MAE (`2.478 m`), yet dropped `S1, S5, S9` (`-1` each -> `48/81`) because some sharp background peaks in Fold 1/3 gained weight simultaneously.

### 7. Should the repaired TCN branch be retained at the candidate level?
**NO.** Across every single paired evaluation — DEV `pairwise` (`265 -> 264`, `-1`), DEV `listwise` (`262 -> 256`, `-6`), DEV `logreg` (`271 -> 270`, `-1`), DEV `c25+adaptive+HGB` (`281 -> 278`, `-3`), AND held-out locked replay (`CPRR-4c` `47/81` -> `CPRR-5` `46/81`, `-1`) — adding TCN candidate features degraded physical referral recovery. Pruning the TCN branch is empirically justified.

### 8. Does exact DP constrained optimization outperform greedy `>20 m` NMS on continuous candidate pools?
No primary advantage. Because continuous candidate pools already restrict selection to clean peak maxima (`min_peak_dist >= 3 m`), greedy and exact DP produce virtually identical primary results (`50 vs 50/81` for `CPRR-0_ref50`; `47 vs 47/81` for `3f` and `4c`; `276 vs 276` greedy/exact on OOF; exact drops `27 -> 23/27` on outer val). Density-damped penalty helped only uncalibrated linear blends (`265 -> 271/585`).

### 9. How sensitive are CPRR vs `50/81` under coordinate noise, shifts, speeds, directions, and seeds?
In [`CPRR_ROBUSTNESS_ANALYSIS.md`](CPRR_ROBUSTNESS_ANALYSIS.md):
- Both `CPRR-0_ref50` (`0` origin swing) and `CPRR-3f` (seed spread `16/16/15`, fold `15/17/15`) show tight seed stability.
- Perturbation testing inside true `[comp_min_m, comp_max_m]` bounds exposed a systematic `-1 to -1.5 m` trailing peak asymmetry (`-2.5 m` shift loses `18` hits vs `+2.5 m` losing `5` hits; `CPRR-3b` gains `+2` hits at `+1.0 m`).

### 10. Why couldn't any candidate model break `50/81` on locked single-pass test despite `63–81/81` oracle headroom?
**Statistical Sample-Size Ceiling (`n <= 9` physical defects):** Each outer training fold contains only **`6` unique documented target sites** (producing `~110–140` correlated positive peak instances from repeated traversals across those same 6 sites). Training a 40+ feature tree/linear model to override `det_soft_box10` on `6` distinct defects causes site-level specialization (succeeding on sharp-impulse sites like `4/5/6/7`, overfitting against broad/subtle signatures like `Site 9` on unseen Fold 3). `rf18_softambig` already sits near the empirical information ceiling extractable from `6` labeled physical targets per fold.

### 11. What is the single practical zero-regression upgrade to freeze right now?
**`CPRR_REFERENCE_50 + c25` (`CPRR-1_c25`):** Retains **every bit** of `50/81` single-pass primary recovery (`9/9` non-negative LOSO, `56/81` 2-pass, `0` origin swing) while adding deterministic `±2.5 m` sub-grid centroid refinement (`K=3` MAE `2.575 -> 2.451 m`, `K=1` MAE `2.513 -> 2.303 m`, `K=5: 63 -> 65/81`) at **`0.007 ms/run` compute overhead** and **zero risk of site overfitting**.

### 12. Is external Category A/B validation possible today?
**Blocked (`Phase M`):** Re-audit confirms zero public datasets combine multi-pass `>= 1 kHz` axle/bogie vibration, continuous metric track chainage, independently verified point defects, and audited negative stretches. Any claim beyond this `9`-site corridor requires collecting new externally labeled corridors under [`CPRR_INDEPENDENT_VALIDATION_PROTOCOL.md`](CPRR_INDEPENDENT_VALIDATION_PROTOCOL.md).

### 13. Which IEEE publication path matches all facts honestly?
**Narrative C** in [`CPRR_IEEE_PAPER_DECISION.md`](CPRR_IEEE_PAPER_DECISION.md): Present the verified temporal repair diagnostic + continuous `50/81` + centroiding stabilization alongside the rigorous candidate-level CPRR negative/conditional finding (`283/585` DEV vs `47/81` locked test, TCN pruning, `n <= 9` finite-site statistical barrier). Do not submit Narrative B claiming superiority over `50/81`.
