# CPRR Compute Profile & Runtime Overhead (`Phase N`)

Sources: [`evidence/phase_ch_dev_summary.json`](evidence/phase_ch_dev_summary.json), [`evidence/phase_j_dev_ladder.csv`](evidence/phase_j_dev_ladder.csv), [`evidence/frozen_cprr_replay.csv`](evidence/frozen_cprr_replay.csv), [`evidence/phase_k_replay_telemetry.json`](evidence/phase_k_replay_telemetry.json)

## 1. Execution Platform & Environment

- **Workstation GPU:** `NVIDIA GeForce RTX 5070 Laptop GPU` (`8151 MiB` VRAM total; `168–249 MiB` used; `31–33 °C`; idle compute because CPRR candidate models execute cleanly on CPU without GPU contention).
- **Thread Discipline:** `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.
- **Stage Execution Times:**
  - `Phase A–B` (18-feat RF + continuous mapping reproduction + 31-miss taxonomy + oracle pools): `24.99 s` (`task-8141`).
  - `Phase C–H` (36-pool candidate extraction + `44` double-disjoint dev models across 9 fold-seeds × 4 inner folds): `146.64 s` (`task-8217`).
  - `Phase J` (16-config full ablation ladder + 146-sec cached HGB fits) + `Phase K` pre-fixed replay: `212.62 s` total.
  - `Phase K` isolated post-fix scaffold + 81-draw perturbation replay: `87.15 s` (`task-8422`).
- **Diagnostic Lesson on Profiling Overhead:** Enabling Python `tracemalloc.start()` around `HistGradientBoostingClassifier` slowed each fit by **4.8×** (`0.723 s` without `tracemalloc` -> `3.475 s` with `tracemalloc` on `f1_s42`). Production and benchmark suites avoid Python allocation hooks cleanly.

## 2. Per-Traversal Inference Cost & Operational Feasibility

| Component / Arm | Mean Outer Fold Fit + Inf Time (s) | Per-Run Scoring Latency (`ms / run`) | GPU Required? | Practical Field Deployability |
|---|---:|---:|---|---|
| **`CPRR-0_ref50` (`det_soft_box10`)** | 0.0002 s | **`0.007 ms`** | No | Trivial (`< 1 ms` CPU) |
| **`CPRR-1_c25` (`±2.5 m` centroid)** | 0.0002 s | **`0.007 ms`** | No | Trivial (`< 1 ms` CPU, zero new training) |
| **`CPRR-2_adaptive` (`morph_adaptive`)** | 0.0004 s | **`0.085 ms`** | No | Real-time (`< 0.1 ms`) |
| **`CPRR-6_logreg` (Linear L2 residual)** | 0.0035 s | **`1.937 ms`** | No | Real-time (`< 2 ms`) |
| **`CPRR-3f_res25_hgb_morph_det` (Locked)** | 0.2165 s | `157.084 ms` (incl. outer-train fit in script timer) | No | Sub-`5 ms` inference once fitted (`0.22 s` total train+inf) |
| **`CPRR-4c_c25_adaptive_res25_hgb`** | 0.3997 s | `307.457 ms` (incl. outer-train fit) | No | Sub-`5 ms` inference once fitted (`0.40 s` total train+inf) |
| **`CPRR-5` (+TCN features)** | 0.4551 s | `340.991 ms` (incl. outer-train fit) | No | Worse accuracy + extra upstream TCN compute |

> **Streaming Safety Note:** Using strictly causal `STREAMING_SAFE_FEATURES` (`CPRR-3e_res25_hgb_stream39`, `0.3587 s` fold fit+inf) eliminates whole-corridor percentile normalization (`det_corridor_rank_pct`, `det_score_z_run`, `rel_mad_within_run_z`) while preserving exact `281/585` DEV OOF performance, making onboard real-time edge inference feasible (`< 10 ms` per traversal after candidate peak emission).
