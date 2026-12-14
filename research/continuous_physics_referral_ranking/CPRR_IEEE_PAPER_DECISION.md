# IEEE Paper Positioning & Narrative Decision (`Phase P`)

*(Note: Structured decision & framing analysis only — no IEEE manuscript text drafted here.)*

## 1. Evaluation of Candidate Paper Narratives Against Verified Evidence

| Narrative Option | Core Claim | Empirical Support Status | Reviewer Vulnerability | Recommendation |
|---|---|---|---|---|
| **Narrative A (Diagnostic + Continuous Stabilization)** | Window AUC (`0.849 -> 0.860`) fails to predict budget-`K` field referrals; continuous `box10` eliminates `±14/81` grid-origin aliasing (`50/81`, `0` swing) and centroiding cuts MAE to `2.45 m`, while negative TCN/feature ablations explain the empirical ceiling on `n <= 9` physical sites. | **100% Supported.** Every claim backed by exact replay, zero cherry-picking, honest negative TCN & neural-repair findings. | Moderate risk of sounding purely negative/observational unless paired with the systematic CPRR candidate ranking investigation. | **Viable Fallback / Core Foundation** |
| **Narrative B (CPRR Method Superiority Claim > `50/81`)** | Proposes `CPRR` learned candidate ranking + adaptive scales as a strictly stronger onboard defect detector beating `50/81`. | **FALSIFIED BY PHASE K.** Dev winner `CPRR-3f` dropped `50 -> 47/81` (`-3`) on locked primary replay; `CPRR-4c` fell `-5` on Site 9. | **Fatal rejection.** Any claim that candidate LTR beats `50/81` at primary 1-pass K=3 fails LOSO & locked replay checks immediately. | **REJECT** |
| **Narrative C (Reframing Inspection via Continuous Physical Referral Ranking + Honest Generalization Limits)** | Combines verified neural temporal repair + continuous `50/81` origin-invariant physics baseline (`Phase A–B`) with a principled zero-leakage candidate ranking architecture (`Phase C–K`), proving candidate physics rescues `S4/S5/S6/S7` (`+6` in `CPRR-4c`, `57/81` 2-pass) and wins double-disjoint DEV (`283/585`), while rigorously diagnosing why finite site count (`n <= 9`) blocks surpassing `50/81` reliably in single-pass operation. | **Strongest Scientific Framing.** Balances constructive architectural modeling (`model_training/cprr/` + `65/81` `K=5` + `-13.3%` MAE) with ironclad methodological discipline (double-disjoint `(3-k)` OOF, single locked test replay, honest negative report). | None on integrity; requires explicit emphasis that historical corridor has `n <= 9` physical sites and external validation remains open (`BLOCKED`). | **RECOMMENDED (`Narrative C`)** |

## 2. Publication Strategy & Safeguards Before Any Manuscript Update

1. **Title & Contribution Scope:** Position as *"Continuous Physics-Aware Referral Ranking for Railway Onboard Vibration Inspection: Resolving Spatial Aliasing, Temporal Interference, and Finite-Corridor Generalization Limits"* (or *"Why Higher Window AUC Fails Physical Inspection..."* unified benchmark + CPRR study).
2. **Primary Tables to Retain:**
   - Trajectory table from `TRACK-OT++ v1 (10/81)` -> `Orig V2 (36/81)` -> `Repaired V2 (44/81)` -> `rf18 LTS (47/81)` -> `CPRR_REFERENCE_50 (50/81)` -> `CPRR-1_c25 (50/81, MAE 2.45m, K=5 65/81)` -> `CPRR-3f / 4c (47/81, MAE 2.23m, 2-pass 57/81)`.
   - Clear **NONDEPLOYABLE ORACLE** disclosure row (`63/81` top-5 NMS, `74/81` raw peaks, `81/81` multiscale union).
   - Paired Dev (`276 -> 283/585`) vs Locked Test (`50 -> 47/81`) & LOSO table demonstrating why sparse cross-site generalization blocks heavier candidate LTR without external labeled corridors (`Phase M`).
3. **Zero Claims Prohibited:** Never present `63–81/81` oracles, Fold-2 spikes (`21/27`), `57/81` 2-pass consensus, or `18`-feature column-order swings as general single-pass improvements over `50/81`.
