# Test exposure register

All analyses in the `research/rail-vivid-deep-diagnosis` campaign strictly distinguish **legitimate development evidence**, **previously exposed retrospective replay**, **diagnostic-only nondeployable oracle upper bounds**, and **future independent evaluation**.

## 1. Historical test exposure chronology (prior to deep diagnosis)

| Phase / commit | Exposed partition | What was opened & known before this study | Impact on valid inference |
| --- | --- | --- | --- |
| Phase IV / `run_spatial_benchmark.py` (`5ae6e45`) | Held-out test (`81` opp) | Primary 1-pass `5 m` recovery (`42/81` local, `44/81` `local_then_smooth`, `28/81` RF/RAIL-CARE, `10/81` greedy / `14/81` exact `TRACK-OT++`) plus all grid/origin/budget/tolerance sweeps. | Baseline corridor outcomes and origin sensitivity (`40`–`49`) are publicly known prior art. |
| Original V2 (`a8c998b`) & `physics_development` (`8b1ac92`) | Held-out test (`81` opp) & outer validation (`27` opp) | Compact V2 (`36/81` greedy, `42/81` exact) and supplementary validation 18-feature raw RF (`20/27` greedy, `22/27` exact vs `12/27` RF-66). | Outer validation saturation at `K=3` (`27/27`) was known; `rf18` test behavior remained unexamined until repair. |
| Temporal repair (`e866425` -> `7f66bbf`) | Held-out test (`81` opp) & outer train OOF fusion (`fusion.json`) | Held-out outcomes for `rf18` (`47/81`), `blend25_narrow` (`44/81`), `rf66` (`42/81`), `rf84` (`41/81`), secondary grid/tolerance flips, and per-site `[S1..S9]` gain/loss (`47` vs `44` vs `42`) published. | Held-out test cannot be claimed as untouched validation; secondary test-grid sweeps establish the motivation for Phases A–F. |

## 2. Partition discipline within `research/rail-vivid-deep-diagnosis`

| Investigation component | Data permitted | Strict guardrails | Classification |
| --- | --- | --- | --- |
| Cache construction (`build_diagnosis_cache.py`) | Prepared metadata, waveforms, outer checkpoints, `oof_fusion` inner checkpoints | Reproduces locked `7f66bbf` checkpoints with zero retraining; keeps raw arrays/coords local in `private_cache`. | Lineage verification |
| Phase B1 (`grid_aliasing.csv`) | Frozen predictions from `7f66bbf` across `(grid_m, origin_m)` | Fixed model weights only; no optimization of grid phase to test hits. | Descriptive sensitivity |
| Phase B2 (`subgrid_validation.csv`) | **Outer `validation` (`K=1, 3`) + `train_inner_oof` (`K=3, 5`, `585` opp)** | **Zero access to `test` scores or test targets during candidate design or selection.** | Legitimate development |
| Phase B3 (`coordinate_uncertainty_*`) | Raw peak timing scatter + Monte Carlo synthetic shifts | Perturbations are explicitly synthetic stress tests; zero ground-truth noise calibration. | Uncertainty audit |
| Phase C (`site_error_taxonomy.csv`) & Phase E1 (`fusion_interference_by_site.csv`) | `7f66bbf` held-out & dev predictions | Post-hoc forensic failure attribution of existing frozen arms (`47/81` vs `44/81` vs `44/81`); never used to fit gates. | Retrospective forensics |
| Phase E3/F/D3/D4/G (`*_dev.csv`) | **`validation` + `train_inner_oof` ONLY** | Every ablation, permutation, conservative fusion rule, classifier, NMS policy, and weak-label weight trained/evaluated strictly on development. | Legitimate development |
| Phase F Oracles (`oracle_upper_bounds.csv`) | Ground-truth site positions at diagnostic stages 0–6 | Explicitly flagged `NONDEPLOYABLE_ORACLE_EXCEPT_STAGE5` in schema and text; estimates ceiling only. | Nondeployable bound |
| Phase J/K Controlled Replay (if triggered) | Single frozen dev winner evaluated ONCE on `test` across workloads | Zero parameter edits after opening `test`; paired site-by-site and LOSO disclosed alongside primary score. | Exposed retrospective replay |

## 3. Remaining exposure bias statement

Even when all new parameters (e.g., smoothing bandwidth, peak-only NMS, conservative fusion gating) are selected exclusively on `validation` (`27` lists × `K=1, 3`) and `train_inner_oof` (`585` opportunities across 5 sites × 13 runs per fold), the **physical `9`-site inventory is identical to prior exposed campaigns**: training sites `[5..9]` in Fold 1 overlap held-out sites in Folds 2 and 3. Consequently, any gain observed in this campaign provides **diagnostic and retrospective mechanism evidence on one 1.4 km corridor** and **cannot establish independent external generalization** without an unexposed multi-corridor evaluation (Phase L).
