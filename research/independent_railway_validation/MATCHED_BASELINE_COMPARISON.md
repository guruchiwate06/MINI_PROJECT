# Matched Baseline Comparison & Seed-Collapsed Benchmark Reconciliation (Phase I)

**Artifact Table:** [SEED_COLLAPSED_BENCHMARK_RESULTS.csv](SEED_COLLAPSED_BENCHMARK_RESULTS.csv)  
**Machine-Readable Summary:** [historical_audit_summary.json](evidence/historical_audit_summary.json)

## 1. Purpose

Historical Rail-VIVID evaluations report physical inspection hits over **`81` opportunities** (`9` physical sites repeated across `3` combined-split test runs per fold = `27` unique `(run, site)` physical opportunities × `3` Random Forest seeds `{42, 43, 44}`). Because seed replication inflates the denominator without adding physical defects, this table collapses every baseline and candidate system to:
1. Raw hits `/ 81` and hit rate (`%`),
2. **Seed-collapsed mean hits `/ 27`** (effective physical `(run, site)` denominator) and per-seed hit vector where preserved,
3. Defect-type breakdown: **Joints (`63` = `7` sites × `9`)** vs **Turnouts (`18` = `2` sites × `9`)**,
4. **Site-level leave-one-site-out (`LOO`) range out of `72`** and inter-site SD (`%`).

## 2. Matched Seed-Collapsed Benchmark Table (K=3, tol=5.0 m, spacing > 20 m, Greedy Selector)

| Model / Arm | Hits / 81 | Raw Rate (%) | Mean / 27 (Effective Physical) | Per-Seed Hits / 27 (SD) | Joints / 63 (%) | Turnouts / 18 (%) | Site Mean ± SD (%) | LOO Range / 72 | Per-Site Profile (`S1..S9`, /9 opps each) |
|---|---:|---:|---:|---|---:|---:|---|---:|---|
| `original_v2` | 36 | 44.44 | 12.00 | — | 27 (42.86) | 9 (50.00) | 44.44 ± 33.33 | 27–36 | `S1:6;S2:0;S3:9;S4:3;S5:6;S6:0;S7:3;S8:3;S9:6` |
| `archive_local_then_smooth` (RF+TCN) | 44 | 54.32 | 14.67 | — | 30 (47.62) | **14 (77.78)** | 54.32 ± 37.86 | 35–44 | `S1:5;S2:0;S3:9;S4:6;S5:8;S6:2;S7:1;S8:4;S9:9` |
| `blend25_18_narrow_weighted_e8_local_then_smooth` | 44 | 54.32 | 14.67 | — | 33 (52.38) | 11 (61.11) | 54.32 ± 29.63 | 35–43 | `S1:2;S2:3;S3:9;S4:5;S5:6;S6:4;S7:6;S8:1;S9:8` |
| `rf18_local_then_smooth` (5m grid, `o=0`) | 47 | 58.02 | 15.67 | — | 35 (55.56) | 12 (66.67) | 58.02 ± 22.07 | 38–44 | `S1:3;S2:4;S3:9;S4:5;S5:7;S6:4;S7:6;S8:3;S9:6` |
| `CPRR-3f_res25_hgb_morph_det` | 47 | 58.02 | 15.67 | — | 37 (58.73) | 10 (55.56) | 58.02 ± 26.51 | 38–45 | `S1:4;S2:2;S3:9;S4:6;S5:4;S6:7;S7:2;S8:6;S9:7` |
| `CPRR-0_ref50` (`0.5m` cont. + soft-ambig) | 50 | 61.73 | 16.67 | — | 40 (63.49) | 10 (55.56) | 61.73 ± 25.53 | 41–48 | `S1:5;S2:3;S3:9;S4:6;S5:4;S6:7;S7:2;S8:6;S9:8` |
| `CPRR-1_c25` (centroid refinement) | 50 | 61.73 | 16.67 | — | 40 (63.49) | 10 (55.56) | 61.73 ± 25.53 | 41–48 | `S1:5;S2:3;S3:9;S4:6;S5:4;S6:7;S7:2;S8:6;S9:8` |
| `PCMC-0_ref50_c0` | 50 | 61.73 | 16.67 | `18;17;15` (`1.528`) | 40 (63.49) | 10 (55.56) | 61.73 ± 25.53 | 41–48 | `S1:5;S2:3;S3:9;S4:6;S5:4;S6:7;S7:2;S8:6;S9:8` |
| `PCMC-0b_ref50_c25` | 50 | 61.73 | 16.67 | `18;17;15` (`1.528`) | 40 (63.49) | 10 (55.56) | 61.73 ± 25.53 | 41–48 | `S1:5;S2:3;S3:9;S4:6;S5:4;S6:7;S7:2;S8:6;S9:8` |
| `PCMC-6_perm5_raw_coinc` | 52 | 64.20 | 17.33 | `17;19;16` (`1.528`) | 41 (65.08) | 11 (61.11) | 64.20 ± 25.32 | 43–49 | `S1:4;S2:3;S3:9;S4:5;S5:6;S6:9;S7:6;S8:3;S9:7` |
| `PCMC-2_perm5_base` (**Frozen PCMC**) | **53** | **65.43** | **17.67** | `17;19;17` (`1.155`) | 41 (65.08) | 12 (66.67) | 65.43 ± 23.86 | 44–50 | `S1:4;S2:3;S3:9;S4:6;S5:6;S6:9;S7:4;S8:5;S9:7` |
| `PCMC-1_ens9_base` (retrospective ref) | 54 | 66.67 | 18.00 | `18;18;18` (`0.000`) | 42 (66.67) | 12 (66.67) | 66.67 ± 23.57 | 45–51 | `S1:6;S2:3;S3:9;S4:6;S5:6;S6:9;S7:3;S8:6;S9:6` |
| `PCMC-3_ens9_reg_b1` (retrospective ref) | 54 | 66.67 | 18.00 | `18;18;18` (`0.000`) | 42 (66.67) | 12 (66.67) | 66.67 ± 23.57 | 45–51 | `S1:6;S2:3;S3:9;S4:6;S5:6;S6:9;S7:3;S8:6;S9:6` |

## 3. Disentangling Spatial Benchmark Claims (`spatial_benchmark/summary.csv` & `followup/`)

A common misreading of prior reports compares pooled or mismatched grid origins against single-origin evaluations. Our verified audit across `model_training/rail_care/evidence/spatial_benchmark/summary.csv` at primary `budget = 3`, `tolerance_m = 5.0` shows:

| Arm (`spatial_benchmark`) | Origin `0.0 m` (`matches/81`) | Origin `2.5 m` (`matches/81`) |
|---|---:|---:|
| `rail_care` | 28 | 19 |
| `rf` | 28 | 22 |
| `rf_local` | 35 | 31 |
| `rf_tcn` | 36 | 36 |
| `rf_tcn_contrast_only` | 36 | 33 |
| `rf_tcn_local` | **42** | 39 |
| `rf_tcn_moving_average` | 41 | **41** |
| `track_ot_full` | 10 | 12 |

And at expanded budgets/tolerances (`origin_m = 0.0 m`), `rf_tcn_moving_average` reaches `46` (`K=3, tol=10 m`), `49` (`K=3, tol=15 m`), `59` (`K=5, tol=5 m`), `64` (`K=10, tol=5 m`), and `80` (`K=10, tol=15 m`). Note that the `51/81` historical figure cited in external review arises from loosening matching/fusion settings (`rf_tcn_local` / fusion variants at `15 m` tolerance — specifically `51/81` for `rf18` at `15 m` tolerance in Phase II/repair tables and `54–55/81` for `arc` at `15 m` or two traversals), NOT under the primary matched `1-traversal, K=3, 5 m tolerance` rule where archived `rf_tcn_local_then_smooth` stands at `44/81` (`PCMC-2_perm5_base` stands at `53/81`).

## 4. Key Takeaway

On the effective physical sample size of **`N = 27 (run, site)`** opportunities across **`9` physical sites**, the difference between `archive_local_then_smooth` (`14.67/27`), `rf18_local_then_smooth` (`15.67/27`), `CPRR-0_ref50` (`16.67/27`), and `PCMC-2_perm5_base` (`17.67/27`) spans **`+3.00` physical hits per pass (`+11.11 pp`)** — large in practical engineering terms, yet concentrated in **`N = 9` sites**, which governs statistical power in the paired-site audit.
