# CPRR Independent Validation Protocol (Phase M)

## 1. Status Verification Against Screened External Inventory

Re-verifying the `14`-dataset compatibility register audited in [INDEPENDENT_VALIDATION_FEASIBILITY.md](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_cprr/research/rail_vivid_deep_diagnosis/INDEPENDENT_VALIDATION_FEASIBILITY.md) (`CITEF Zenodo 16569018`, `OnboardEU`, `DR-Train`, `Zorbas`, `AIRCAT`, `ETH Precise Loc.`, `Reetz Rig`, `RailAI/VSAA`, `Iron Ore Line`, `Bragança Freight`, `DLR HavenZuG`, `Brisbane MEMS`, `Dublin–Belfast`, `OSDaR23`):
- **External Category A/B Confirmation Status: `BLOCKED`** (zero currently accessible public datasets possess simultaneous multi-pass high-rate vibration `>= 1 kHz`, continuous corridor chainage, independently surveyed point-defect coordinates, **and** complete audited negative support stretches).
- Unsupervised anomaly scores on unlabeled cohorts (`DR-Train`) **MUST NOT** be fabricated into pseudo-ground-truth targets.

---

## 2. Frozen CPRR External Validation Specification Package

Before any external corridor data is unlocked for zero-shot evaluation:
1. **Model & Extractor Freeze:** `cprr_frozen_model.json` pinning exact preprocessing statistics (`mean`, `std`), trained weights/trees, `build_continuous_map(..., kernel="box", radius_m=10.0, step_m=0.5)`, `extract_continuous_peaks`, and `select_referrals(..., budget=3, min_spacing_m=20.0)`.
2. **Minimum External Data Admission Criteria:**
   - Sampling rate `>= 1000 Hz` across bogie/axle vertical channels (`units` calibrated or normalized against self-run background annulus `[15, 45] m`).
   - Continuous metric track chainage (`<= 2 m` GPS/odometer repeatability) across `>= 4` passes per corridor.
   - Pre-registered target catalog `{id, chainage_m, defect_type}` + audited `[start_m, end_m]` confirmed-intact negative spans.
3. **Evaluation Endpoint & Sample Size:**
   - Apply the exact fixed-workload endpoint (`1` pass, `K = 3` referrals/km equivalent or corridor-matched budget, `> 20 m` separation, `tol = 5.0 m` one-to-one matching).
   - Paired corridor comparison requires `>= 30–35` independent corridors (`UNCERTAINTY_AND_DEPENDENCE.md`) for formal inferential power; `1–2` external corridors serve strictly as falsifiable feasibility checks.
4. **Pre-Declared Success Criterion:** Outperform frozen `CPRR_REFERENCE_50` on out-of-corridor `K=3` physical recovery AND `Recall@3` without degrading `K=1` or single-site LOSO stability.
