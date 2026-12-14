# CPRR Baseline & Locked Retrospective Comparison (`Phase K`)

All evaluations share **identical `81` common-support site-traversal opportunities** across the 3 outer folds × 3 random seeds (`n_eff <= 9` physical sites). Candidate-level arms (`CPRR-*`) evaluate against full per-run observed connected-component scaffolds (`support_scaffold`) in [`evidence/frozen_cprr_replay.csv`](evidence/frozen_cprr_replay.csv).

## 1. Historical Trajectory & Frozen Primary Replay (`1-Pass, K=3, Tol <= 5 m, > 20 m Spacing`)

| Model / System | Spatial Grid / Representation | Primary Greedy (`exact`) / 81 | Primary Rate | Loc. MAE (m) | Tol<=10m | Tol<=15m | K=1 | K=5 | 2-Pass Consensus (`exact`) | 3-Pass (`/27`) | Source |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Original TRACK-OT++ (`v1`)** | Legacy fixed | 10/81 (`14`) | 12.35% | — | — | — | — | — | — | — | Deep Diagnosis Freeze |
| **Original V2 (`compact`)** | Discrete 5 m | 36/81 (`42`) | 44.44% | — | — | — | — | — | — | — | Deep Diagnosis Freeze |
| **Historical Local RF + TCN** | Discrete 5 m | 42/81 (`42`) | 51.85% | — | — | — | — | — | — | — | Deep Diagnosis Freeze |
| **Repaired V2 (`blend25_narrow`)** | Discrete 5 m LTS | 44/81 (`44`) | 54.32% | 2.172 | 45 | 50 | — | — | 50/81 | — | Deep Diagnosis Replay |
| **18-Feature RF (`rf18_lts`)** | Discrete 5 m (`origin=0`) | 47/81 (`47`) | 58.02% | 2.117 | 48 | 51 | — | — | 54/81 | — | Deep Diagnosis Replay |
| **Continuous Logit Fusion** | `cont_box10` (`step=0.5 m`) | 49/81 (`47`) | 60.49% | 2.542 | 50 | 53 | — | — | **60/81** | — | Deep Diagnosis Replay |
| **`CPRR_REFERENCE_50` (Curve)** | `cont_box10` (`eval_referrals`) | **50/81** (`48`) | **61.73%** | 2.705 | 52 | 55 | — | — | 56/81 | — | `phase_a_reproduction.csv` |
| **`CPRR-0_ref50` (Peak Pool)** | `box10_local_max` | **50/81** (`50`) | **61.73%** | 2.575 | 52 | 55 | **23** | 63 | 56/81 (`54`) | **22/27** | `frozen_cprr_replay.csv` |
| **`CPRR-1_c25`** | `box10_local_max` + `±2.5m` centroid | **50/81** (`50`) | **61.73%** | 2.451 | 52 | 55 | **23** | **65 (+2)** | 56/81 (`54`) | **22/27** | `frozen_cprr_replay.csv` |
| **`CPRR-2_adaptive`** | `morph_adaptive_box5_10` | 48/81 (`48`) | 59.26% | 2.478 | 51 | 54 | **23** | 63 | 54/81 (`52`) | **22/27** | `frozen_cprr_replay.csv` |
| **`CPRR-3f_res25_hgb_morph_det` (Locked Winner)** | `res25 HGB (morph+det)` | **47/81** (`47`) | 58.02% | 2.453 | 50 | 52 | 18 | 61 | **56/81 (`56`)** | 21/27 | `frozen_cprr_replay.csv` |
| **`CPRR-4c_c25_adaptive_res25_hgb`** | `c25 + adaptive + res25 HGB` | 47/81 (`47`) | 58.02% | **2.232** | **53 (+1)** | 55 | 16 | 61 | **57/81 (`57`)** | **22/27** | `frozen_cprr_replay.csv` |
| **`CPRR-5_c25_adaptive_res25_hgb_tcn`** | Same + 4 TCN cols | 46/81 (`46`) | 56.79% | 2.244 | **53 (+1)** | **56 (+1)** | 16 | 60 | **57/81 (`57`)** | **22/27** | `frozen_cprr_replay.csv` |
| **`CPRR-6_c25_adaptive_res25_logreg`** | `c25 + adaptive + res25 LogReg` | 46/81 (`46`) | 56.79% | 2.272 | 51 | 54 | 20 | 62 | 54/81 (`54`) | 16/27 | `frozen_cprr_replay.csv` |

## 2. Primary Takeaway

- **NO tested CPRR variant outperformed `CPRR_REFERENCE_50` (`50/81`) on the primary single-pass `K=3, tol <= 5 m` retrospective metric.**
- **`CPRR-1_c25` (`±2.5 m` centroid refinement only)** tied `50/81` while cutting primary localization MAE (`2.575 -> 2.451 m`, `-4.8%`), cutting K=1 MAE (`2.513 -> 2.303 m`, `-8.4%`), and improving **K=5 recall (`63 -> 65/81`, Site 6 `7/9 -> 9/9`)**.
- Learned candidate reranking (`CPRR-3f` and `CPRR-4c`) **did improve localization MAE (`2.575 -> 2.232 m` for `4c`), tolerant/multi-pass endpoints (`53/81` tol<=10m; `57/81` 2-pass exact for `4c`), and difficult sites (`S4, S6, S7`)**, but transferred poorly onto held-out Site 9 (`-1` to `-5`) under single-pass `K=3` prioritization.
