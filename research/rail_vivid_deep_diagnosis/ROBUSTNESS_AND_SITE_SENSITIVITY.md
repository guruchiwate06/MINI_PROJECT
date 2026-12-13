# Robustness, Paired Site Sensitivity & Leave-One-Site-Out Analysis (Phase I)

## 1. Executive Summary
- **`rf18_lts`'s `+3` advantage (`47/81` vs `archive_lts 44/81`) is NOT site-robust:** Leaving out **Site 2** (`S2` dropped) reverses the margin to **`-1`**, leaving out **Site 7** reverses it to **`-2`** ([loso_sensitivity.csv](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/loso_sensitivity.csv)), and across the `10` translational `5 m` grid origins, `archive_lts` beats `rf18` in **`7/10` origins (`mean 42.4 vs 40.8/81`)**.
- **Among all tested models, ONLY `dev_winner_p_rf18_softambig_cont_box10` (`50/81`) holds non-negative Leave-One-Site-Out sensitivity (`LOSO range: [0, +7]`) against `baseline_rf18_lts` across EVERY dropped site AND complete origin invariance (`50/81` at all `5` tested support origins)** ([frozen_replay_loso.csv](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/frozen_replay_loso.csv)).
- **`expD_logit_blend25_cont_box10` (`49/81`, `60/81` in 2-pass) and `dev_winner_p_hgb12_cont_box10` (`48/81`) strongly outperform `baseline_blend25_narrow` (`44/81`) and `expB_hgb18_lts` (`39/81`),** yet each loses `1–2` hits vs `rf18@0.0` when `Site 9` is dropped (`LOSO min = -1` and `-2`).

---

## 2. Historical & Experimental Leave-One-Site-Out (LOSO) Sensitivity

Sources: [loso_sensitivity.csv](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/loso_sensitivity.csv), [frozen_replay_loso.csv](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/frozen_replay_loso.csv), [frozen_replay_by_site.csv](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/frozen_replay_by_site.csv).

### 2.1 Historical Comparator Pairs (`5 m, origin = 0.0, K=3, tol = 5.0 m`)
| Comparison (`Model A` vs `Model B`) | Full `81` Delta | LOSO Min / Max (`8` sites) | Negative LOSO Count (`<0`) | Site-by-Site Dropped Deltas (`Drop S_k -> Delta`) | Fold & Seed Breakdown |
| --- | --- | --- | --- | --- | --- |
| `rf18_lts` vs `archive_lts` | `+3` | **`-2` / `+6`** | **`2 / 9` (`S2, S7`)** | `S1:+5; S2:-1; S3:+3; S4:+4; S5:+4; S6:+1; S7:-2; S8:+4; S9:+6` | `s42:+1, s43:+1, s44:+1`; `F1:+2, F2:0, F3:+1` |
| `rf18_lts` vs `blend25_lts` | `+3` | `+1` / `+5` | `0 / 9` | `S1:+2; S2:+2; S3:+3; S4:+3; S5:+2; S6:+3; S7:+3; S8:+1; S9:+5` | `s42:+1, s43:+1, s44:+1`; `F1:+2, F2:+1, F3:0` |
| `blend25_lts` vs `archive_lts` | `0` | **`-5` / `+3`** | `3 / 9` | `S1:+3; S2:-3; S3:0; S4:+1; S5:+2; S6:-2; S7:-5; S8:+3; S9:+1` | `s42:0, s43:0, s44:0`; `F1:0, F2:-1, F3:+1` |
| `rf18_lts` vs `archive_full` | `+37` | `+30` / `+36` | `0 / 9` | `S1..S9: +30..+36` | `F1:+10, F2:+15, F3:+12` |

### 2.2 Experiment G Locked Interventions vs. `baseline_rf18_lts` (`47/81`)
| Arm | `S1` | `S2` | `S3` | `S4` | `S5` | `S6` | `S7` | `S8` | `S9` | Total (`81`) | Delta vs `rf18_lts` | LOSO Min..Max (`8` sites) | Robustness Assessment |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline_rf18_lts` (`5m@0`) | `3` | `4` | `9` | `5` | `7` | `4` | `6` | `3` | `6` | `47` | `0` | `0..0` | Fragile to `5m` origins (`33..47/81`). |
| `baseline_blend25_narrow_lts` | `2` | `3` | `9` | `5` | `6` | `4` | `6` | `1` | `8` | `44` | `-3` | `-5..-1` | Strict degradation on 4 sites (`S1,S2,S5,S8`). |
| `baseline_archive_lts` | `5` | `0` | `9` | `6` | `8` | `2` | `1` | `4` | `9` | `44` | `-3` | `-6..+2` | Beats `rf18` when dropping `S2` (`+1`) or `S7` (`+2`). |
| `expB_hgb18_lts` (`5m@0`) | `3` | `3` | `9` | `3` | `0` | `6` | `6` | `0` | `9` | `39` | `-8` | `-11..-1` | Wildly grid-aliased (`33..48/81` across origins). |
| `expA_rf18_cont_box10` | `2` | `4` | `9` | `6` | `5` | `6` | `1` | `6` | `8` | `47` | `0` | `-3..+5` | Zero origin variance (`47` fixed), swaps `S7` (`-5`) for `S6/S8/S9` (`+7`). |
| `dev_winner_p_hgb12_cont_box10` | `3` | `3` | `9` | `6` | `6` | `6` | `3` | `3` | `9` | `48` | `+1` | `-2..+4` | Zero origin variance (`48`), huge `tol=10m` jump (`54/81`); slight drop when omitting `S6`/`S9`. |
| `expD_logit_blend25_cont_box10` | `3` | `4` | `9` | `6` | `6` | `6` | `1` | `5` | `9` | `49` | `+2` | `-1..+7` | Fixes pre-logit TCN interference (`+5` over `blend25`), `2-pass = 60/81`; only `-1` when `S9` dropped. |
| **`dev_winner_p_rf18_softambig_cont_box10`** | **`4`** | **`4`** | **`9`** | **`6`** | `4` | **`7`** | `2` | **`6`** | **`8`** | **`50`** | **`+3`** | **`0..+7`** | **Dominant robustness across origins (`50..50`) and all `9` LOSO subsets (`min = 0`).** |

---

## 3. Methodological & Statistical Cautions (Phase I)

1. **Dependence Warning (`n_eff << 81`):** The `81` primary opportunities collapse onto **`9` physical rail structures traversed repeatedly (`20` runs total)**. Overlapping `1000`-sample sliding windows (`50%` overlap), `3` random seeds (`s42, s43, s44` yield `+1` identical seed differences!), and multiple `5 m` grid origins **do NOT represent independent observations**. Effective independent sample size at the physical object level is **`n <= 9`** (and `n = 4–5` per training split).
2. **Remaining Exposure Bias on Corridor `1`:** Although Experiments A–E locked their selection strictly from `outer_val` (`27` opps) and `train_inner_oof` (`585` opps) without peeking at test sites, the architectural design choices (`cont_box10`, `softambig 6–10 m` radius, `logit_blend25`, `hgb12`) were all formulated after years of domain knowledge on the same 9-site corridor (`TEST_EXPOSURE_REGISTER.md`). Therefore **`50/81` is a cleaner, non-aliased retrospective signal rather than untouched external validation**.
