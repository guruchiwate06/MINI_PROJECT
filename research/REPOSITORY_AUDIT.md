# Repository audit

Snapshot on 9 December 2026 IST. The baseline for the upgrade is `4bcb0bea7e510ba5aaa8bf054915b732f60fe27a` on `research/rail-care`. The 64 unique commits reachable from the six pre-upgrade GitHub branches and their top-level trees are enumerated in [GIT_HISTORY.csv](GIT_HISTORY.csv) and [GIT_BRANCH_TREES.csv](GIT_BRANCH_TREES.csv). Git stores reachable history and branch tips. The repository history has no immutable log of separate push events or inaccessible/deleted refs. The index covers Git objects, while the scientific audit traces files that support specific claims.

| Tree or branch | Research role |
| --- | --- |
| `main`, `src`, `reports`, `notebooks` | Early feature engineering and evaluation lineage. Preserve the early results as historical artifacts with their original splits and definitions. |
| `frontend` | Visualization and application plumbing. Screenshots and UI demonstrations supply no measured detector efficacy. |
| `model-training` | Isolated training pipeline, baseline runs, computational audit, and checked artifacts. Report thresholds and eligible cohorts alongside metrics. |
| `model-training-track-ot-plus-plus` | Original TRACK-OT++ lineage. Three folds × three full fits, 72 stress evaluations, and the visual-control comparison are distinct from the later 45-arm-fit ablation ledger. |
| `research/rail-vivid-followup` | Frozen bounded scorer, matched-score replays, 45/45 ablation ledger, camera and calibration evidence, and RF plus TRACK-OT++ complementarity. |
| `research/rail-care` | Reliability gate, failed matched-weight controls, spatial sensitivity, and DR-Train registry and QC aggregates. |
| `research/rail-bench` | Evidence and protocol extension for the manuscript. The Git branch name is internal. KIT already uses RAIL-BENCH publicly. [Prior use](https://www.mrt.kit.edu/railbench/benchmarks) |

The local paper folder retains the three previously selected papers. Model checkpoints, raw signals, raw camera files, local maintenance paths and reconstructed manifests stay on the research host. [Historical experiment registry](HISTORICAL_EXPERIMENT_REGISTRY.csv)
