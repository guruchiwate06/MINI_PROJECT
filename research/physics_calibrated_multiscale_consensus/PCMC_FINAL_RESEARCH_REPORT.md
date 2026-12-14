# PCMC Final Research Report & Technical Synthesis

## Executive Summary & Explicit Research Verdict

> **OVERALL RESEARCH VERDICT: Category B — Real Pipeline Stabilization Improvement (`50/81 -> 53/81 [Frozen]`, `54/81 [9-seed Ensemble & Unlabeled Directional Alignment]`, `MAE 2.5754 -> 2.1862 m`) With Genuine Scientific Clarification Over Single-RF Variance & Physical Signal Mechanics — Plus Category D Verification That Complex Multi-Scale Persistence / GBDT / Self-Supervised Re-Rankers Do Not Yet Break Past `54/81` Under 9-Site Supervision Scarcity.**

| Configuration | DEV Val (`k=1 / k=3`) | DEV OOF (`k=3 / 585`, Std) | Held-Out Test Primary (`1-pass K=3 t=5m`) | Own-Matched MAE (m) | Min LOSO Delta vs `c25` |
|---|---:|---:|---:|---:|---:|
| `PCMC-0_ref50_c0` (`CPRR-0`) | 21/27 / 27/27 | 276 (`0.06765`) | 50 / 81 (`61.73%`, Exact 50) | 2.5754 | `0` |
| `PCMC-0b_ref50_c25` (`CPRR-1`) | 21/27 / 27/27 | 278 (`0.05777`) | 50 / 81 (`61.73%`, Exact 50) | 2.4606 | `0` |
| **`PCMC-2_perm5_base` [FROZEN]** | 21/27 / 27/27 | **286 (`0.04023`)** | **53 / 81 (`65.43%`, Exact 53)** | 2.4132 | **`+1` (9/9 positive)** |
| **`PCMC-1_ens9_base`** | 21/27 / 27/27 | 279 (`0.04411`) | **54 / 81 (`66.67%`, Exact 54)** | 2.3459 | **`+2` (9/9 positive)** |
| **`PCMC-3_ens9_reg_b1`** | 21/27 / 27/27 | 279 (`0.04411`) | **54 / 81 (`66.67%`, Exact 54)** | **2.1862** | **`+2` (9/9 positive)** |
| `PCMC-6_perm5_raw_coinc` | 21/27 / 27/27 | 284 (`0.03845`) | 52 / 81 (`64.20%`, Exact 52) | 2.5013 | `-1` |
| `PCMC-5_ens9_ms_coinc` | **22/27** / 27/27 | 283 (`0.03913`) | 50 / 81 (`61.73%`, Exact 50) | 2.4178 | `-4` |

---

## Direct Evidenced Answers to Research Questions `1–16`

1. **Q1 (`274/585` vs `276/585` OOF & Full Grid vs Peak Scaffold Exact Selection):**
   Resolved (`PCMC_REFERENCE_REPRODUCTION.md`). Evaluating `build_continuous_map` on the raw `0.5 m` grid yields `274/585` greedy (`273/585` exact) on OOF and `50/81` greedy (`48/81` exact) on Test because `exact_additive` splits plateaus across opposing `>20 m` shoulders. Restricting to `local_max` peaks (`extract_continuous_peaks`) eliminates shoulder-splitting cleanly (`276/585` OOF greedy/exact; `50/81` test greedy/exact; `27 -> 23/27` on sparse `outer_val_k3`).
2. **Q2 (Why Reordering `ROBUST18` Columns Swung `50/81` to `45/81`):**
   Resolved (`RF_FEATURE_ORDER_FORENSICS.md`). At `max_features="sqrt"` (`4/18`), scikit-learn's `BestSplitter` Fisher-Yates PRNG draws different correlated 4-feature subsets per internal split when columns are permuted (`mean_std = 0.02039`, `max_diff = 0.2184`, DEV OOF `276–286/585`). Raising `max_features=1.0` shrinks `mean_std` **5.5x** (`0.00370`) at the cost of correlated trees (`276–278/585`). Averaging across seeds (`ens9`) or permutations (`perm5`) removes single-ordering luck cleanly.
3. **Q3 (True Registration Error vs Undocumented Sensor Offsets):**
   Audited (`PHYSICAL_SENSOR_REGISTRATION_AUDIT.md`, `REGISTRATION_CORRECTION_EXPERIMENTS.md`). All `20/20` raw CSVs have uniform `500,000 ns` (`2 kHz`) spacing, interpolated GNSS (`median hold 0.5 ms`, max stalls `0.70 s` on `BtoA_22.5_4`), monotonic chainage, and empirical speeds deviating up to `+28.5%` from nominal (`BtoA_27.5_4 = 35.35 km/h`). Per-sensor `Ch1..Ch6` offsets from the roof GNSS antenna are unpublished (**explicitly blocked**). Bidirectional `AtoB/BtoA` score-map correlation is `r = 0.90–0.96` with shift `<= 0.5–1.0 m`, proving NO large systematic registration clock offset exists.
4. **Q4 (Multi-Channel Timing & `Ch2` Engine Noise):**
   Quantified (`MULTICHANNEL_EVENT_TIMING.md`). `Ch3_BBogie <-> Ch4_BAxle` (`0–1 ms` lag, `93` train + `58` unlabeled high-corr events) and `Ch5 <-> Ch6` (`0.0 ms`, `corr 0.65–0.70`) track tightly, `Ch1 -> Ch3` flips sign `±1.12 s` (`~7–8 m` spacing) on unlabeled transients, and **`Ch2` (Front Axle) passes `corr >= 0.35` on `< 2%` of events** because stationary engine noise keeps `Ch2` RMS flat (`0.353–0.364 g`) across all speeds.
5. **Q5 (Does Supervised or Unlabeled Registration Correction Help?):**
   Trained `sites_tr` constant/speed-`dt` shifts (`B2`, `B3`) overfit multi-meter per-pass scatter (`IQR 4–10 m`, worsening DEV OOF MAE `1.93 -> 2.20 m` and truncating boundary support `585 -> 455`). In contrast, tiny unlabeled `AtoB/BtoA` symmetric half-alignment (`B1`: `<=0.5 m`, `PCMC-3_ens9_reg_b1`) preserves all `54/81` hits of `PCMC-1_ens9_base` while dropping test MAE **`2.3459 -> 2.1862 m`** and cutting `-2.5 m` losses (`32 -> 38/81`).
6. **Q6 (Envelope & Ensemble Convergence Scaling):**
   DEV OOF variance drops sharply from `M=1` (`0.05777`) to `M=5..9` (`0.03868–0.04411`) and saturates by `M=15`. Matched single large RFs (`640`, `1152`, `1920` trees) stay flat at `277–278/585`, whereas `ens_perm5` reaches `286/585`.
7. **Q7 (Can Ensemble Probability Std Predict Peak Failure?):**
   No (`DETECTOR_STABILITY_EXPERIMENTS.md`): `ens_std` scales with Bernoulli variance $\sqrt{p(1-p)}$, averaging `0.0817` on true hit peaks vs `0.0344` on background clutter misses — subtracting raw std hurts true hits.
8. **Q8 (Multi-Scale Peak Correspondence & Splitting):**
   Over `52.6%–70.3%` of true training sites split into `>=2` local maxima at `box5` (`MULTISCALE_PEAK_CORRESPONDENCE.md`), with `~4.1 m` peak drift across scales. Keeping un-attenuated peak height at `box10` + `2.5 m` centroid prevents Site 1 & 2 boundary suppression that penalized multiplicative persistence weighting (`PCMC-4/5` stayed `50/81`).
9. **Q9 (Three-Tier Nondeployable Oracle Separation):**
   On DEV (`CONSTRAINED_ORACLE_HEADROOM.md`), `union_3_5_10` raises `Tier 1 Availability` to `582/585`, YET budget `K=3` caps **`Tier 2 Feasible Exact`** identically at **`351/585`** (`60.0%`, `3` hits per `5`-site train traversal) across `box10`, `union_5_10`, and `union_3_5_10`! On Test (`3` held-out sites/run), `Tier 1 == Tier 2` (`75–76/81` on `box10`, `81/81` on `union_3_5_10`).
10. **Q10 (Time, Frequency, and Wavelength Signatures):**
    `250–450 Hz` bogie PSD fraction surges **`3.44x`** (`0.00843 -> 0.02899`, Fold 1 DEV `AUC = 0.7691`), and bogie-to-body RMS transfer jumps **`1.25x`** (`11.84 -> 14.77`), whereas window kurtosis/impulse drops (`0.31–0.62x`) due to sustained defect-zone chatter lowering peak-over-MAD (`PHYSICS_SIGNAL_RESPONSE_ANALYSIS.md`).
11. **Q11 (Speed Drift & Speed-Invariant Physics):**
    Background clean MAD rises **`+53.5%`** and bogie RMS rises **`+73.2%`** from `20.0 -> 27.5 km/h`, `Ch2` engine RMS stays flat (`-2.5%`), and **`100–450 Hz` clean HF fraction remains speed-invariant (`0.148–0.165`)** (`NUISANCE_RESPONSE_DIAGNOSTICS.md`).
12. **Q12 (Does Transparent Physics Ranking Beat Complex GBDTs?):**
    Yes on DEV (`F2_ms_plus_coincidence` `22/27 val_k1`, `277–283/585 OOF` vs `265/585` linear pairwise ranker), AND `PCMC-6_perm5_raw_coinc` lifts difficult Site 7 on Test (`2/9 -> 6/9`), though boundary persistence penalties offset Sites 1–2 unless omitted (`PCMC-2` `53/81`, `PCMC-1/3` `54/81`).
13. **Q13 (Conditional Phase G Self-Supervised Learning Verdict):**
    Tested cleanly on RTX 5070 (`34.55 s`, `1033 MiB` VRAM): 1D Conv masked reconstruction scored `0.6505` DEV OOF AUC and diluted `rf18_ens9` (`0.9024 -> 0.8975`, `92 -> 91/195`), resulting in clean rejection pre-test (`SELF_SUPERVISED_FEASIBILITY_AND_RESULTS.md`).
14. **Q14 (Was Pre-Registered Protocol & Single Test Exposure Respected?):**
    Yes (`PCMC_EXPERIMENT_PROTOCOL.md`, `PCMC_LEAKAGE_AND_EXPOSURE_AUDIT.md`): `PCMC-2_perm5_base` was frozen strictly on DEV, and `--part test` ran exactly once (`test_exposure_count = 1`), improving test recovery `50 -> 53/81` (`PCMC-1/3` `54/81`) with `9/9` strictly positive LOSO (`+1..+4` frozen, `+2..+6` `ens9`).
15. **Q15 (Compute Efficiency):**
    Parallelizing CPU workers (`18–24` cores) and GPU probes brought full pipeline verification cleanly inside seconds-to-minutes (`PCMC_COMPUTE_PROFILE.md`), with deployable inference CPU-only (`~3 s/run` including full 5-scale waveform+feature extraction).
16. **Q16 (Path to Reliable Deployment & Paper Strategy):**
    Pursue Option B (`PCMC_IEEE_PAPER_DECISION.md`) as a rigorous Diagnostic + Stabilization paper AND require external multi-corridor prospective validation (`PCMC_INDEPENDENT_VALIDATION_PROTOCOL.md`) before operational field rollout, since all `81` retrospective slots repeat only `9` corridor sites.
