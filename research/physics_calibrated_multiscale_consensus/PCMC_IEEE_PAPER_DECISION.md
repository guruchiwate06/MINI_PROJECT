# PCMC IEEE Manuscript Narrative Decision (`Phase P`)

*(Decision memo only — no final IEEE manuscript prose drafted here.)*

---

## 1. Evaluated Manuscript Positioning Options
- **Option A — New Architecture Paper ("PCMC outperforms baselines at 53–54/81"):**
  - *Assessment:* **Partially supported empirically (`53/81` frozen, `54/81` stabilized + unlabeled directional alignment, strict `9/9` positive LOSO), YET fragile as a standalone "novel algorithm" claim** because the winning improvement (`+3` to `+4` hits over `50/81`) comes from **standard bagging stabilization (`ens9` / `perm5`) plus simple unlabeled directional midpoint alignment (`B1`)**, whereas complex learned physics/persistence re-rankers stayed at `48–52/81`! Claiming deep algorithmic novelty around `perm5` / `ens9` would rightly trigger skeptical IEEE reviewer rejection.
- **Option B — Unified Diagnostic + Benchmark Paper ("Why Window AUC Misleads Constrained Inspection, Plus Practical Pipeline Stabilization"):**
  - *Assessment:* **Strongly supported across Phases I–V, Deep Diagnosis, CPRR, and PCMC!** The complete evidence chain (`10/81 -> 36/81 -> 44/81 -> 47/81 -> 50/81 -> 53–54/81`, plus TCN repair, column-order forensics, `Ch2` engine vs `250–450 Hz` bogie physics, 3-tier `K=3` oracle separation, DEV SSL negative control, and `9/9` positive LOSO stabilization) tells a **cohesive, airtight, high-impact engineering story** with zero inflated claims.
- **Option C — Split Method + Audit/Dataset Critique Notes:**
  - *Assessment:* Fragments a coherent narrative; the stabilization (`50 -> 54/81`, `2.58 -> 2.19 m` MAE) and diagnostic root-cause analysis reinforce each other best in one unified paper.

---

## 2. Final Recommendation: **Choose Option B (Integrated Diagnostic, Physics Audit & Stabilization Paper)**
- **Title Direction:** *"Beyond Window Classification: Forensic Failure Decomposition, Physical Signal Stabilization, and Constrained Inspection Referral Evaluation on Onboard Railway Vibration"*
- **Core Verified Claims (All Backed by Passing CI & Exact Audit Logs):**
  1. Window-level ROC-AUC (`0.849 -> 0.860`) fails to measure constrained `K=3` `>20 m` inspection recovery.
  2. Neural encoders (`compact V2 0.466 -> historical 0.937 -> repaired TCN 0.711`, masked `SSL 0.651`) do not improve fixed-budget operational recovery under `9`-site supervision scarcity.
  3. Eliminating single-RF column-order `sqrt`-sampling variance (`perm5` / `ens9`) and tiny (`<=0.5 m`) unlabeled bidirectional offset alignment raises held-out recovery **`50/81 -> 53–54/81`**, slashes test localization MAE **`2.575 -> 2.186 m`**, eliminates seed-to-seed variance (`18/27` across all 3 seeds), and remains **strictly positive on every single Leave-One-Site-Out subset (`9/9` sites)** without touching target labels or adding neural complexity.
  4. Physical signal diagnostics expose why `Ch2` exhibits speed-invariant engine noise (`0.355 g`), why `250–450 Hz` clean bogie energy separates defects (`3.44x`, speed-invariant), and why `9`-site repetition plus undocumented sensor coordinates necessitate multi-corridor prospective validation before field deployment.
