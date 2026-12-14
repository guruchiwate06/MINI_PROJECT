# Candidate-Level TCN Fusion Audit (`Phase G` — Redundancy & Negative Interference Result)

Source evidence: [`evidence/phase_g_candidate_fusion_dev.csv`](evidence/phase_g_candidate_fusion_dev.csv)

## 1. Paired With-TCN (`46` Features) vs Without-TCN (`42` Features) Controls on Strict DEV

We directly tested whether adding candidate-level features derived from the repaired temporal branch (`det_tcn_box10`, `det_tcn_box3`, `det_rf_tcn_diff`, `det_rf_tcn_min`) helps residual candidate rankers on `box10_local_max` double-disjoint OOF and outer validation:

| Ranker Architecture (`alpha=0.25`) | Feature Pool | Val K=1 (`MAE m`) | Val K=3 Greedy / Exact | OOF K=3 Greedy / Exact (`585`) | OOF Slow / Fast | Net TCN Effect on OOF K=3 |
|---|---|---:|---:|---:|---:|---:|
| `pairwise_no_tcn_41` | Without TCN | 21/27 (`1.432`) | 27 / 21 | **265** / 263 | **0.5222** / 0.4404 | — |
| `pairwise_with_tcn_45` | **+ TCN (4 cols)** | 21/27 (`1.432`) | 27 / 21 | **264** / 264 | 0.5111 / 0.4404 | **`-1` greedy (`-0.17 pp`)** |
| `listwise_no_tcn_41` | Without TCN | 21/27 (`1.432`) | 27 / 21 | **262** / 261 | 0.5111 / **0.4364** | — |
| `listwise_with_tcn_45` | **+ TCN (4 cols)** | 21/27 (`1.432`) | 27 / **23** | **256** / 255 | 0.5111 / 0.4242 | **`-6` greedy (`-1.03 pp`)** |
| `logreg_no_tcn_41` | Without TCN | 21/27 (`1.506`) | 27 / 21 | **271** / 271 | **0.5000** / 0.4566 | — |
| `logreg_with_tcn_45` | **+ TCN (4 cols)** | 21/27 (`1.432`) | 27 / 21 | **270** / 270 | 0.4889 / 0.4566 | **`-1` greedy (`-0.17 pp`)** |

## 2. Scientific Verdict for Temporal TCN Retention in CPRR

**Across all three candidate ranker families (`Pairwise`, `Listwise`, and `Logistic Regression`), adding repaired TCN candidate scores degraded strict double-disjoint OOF recovery (`-1`, `-6`, and `-1` opportunities respectively) while offering zero Val K=1 gain.**

- **Root Cause:** Although the repaired temporal encoder improves window-level discrimination (`AUC 0.711`), at candidate level on sparse outer-train folds `det_rf18_softambig` and multi-scale morphology/physics features already subsume any localized temporal edge while avoiding the TCN's false-positive amplitude drift across background anomalies (`Site 8: 50->44` in listwise, `48->46` in logreg).
- **Decision (Honest Negative Pruning):** CPRR retains the **TCN-free physical candidate representation** (`PHYSICS_ONLY_CANDIDATE_FEATURES`), and verifies in `Phase J/K` (`CPRR-5`) whether adding TCN to the final HGB+adaptive architecture shows the same interference. We do **not** retain the neural temporal branch merely for architectural complexity.
