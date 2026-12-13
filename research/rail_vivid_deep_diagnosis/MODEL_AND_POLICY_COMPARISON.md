# Model and Policy Comparison (Phases J–K)

## 1. Pre-Registered Development Selection Discipline

No candidate was promoted using held-out test targets. All 29 combinations in Experiments A–E were evaluated strictly on:
- **`outer_val` (`K=1`, `27` opps & `K=3` exact, `27` opps)** (since `outer_val K=3 greedy` saturates at `27/27`), AND
- **`train_inner_oof` (`K=3` & `K=5`, `585` genuine multi-site opps)** with `>= 20 m` boundary guards ([experiment_ladder_dev.csv](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/experiment_ladder_dev.csv)).

Top development promotion winners (passing `val_k1 >= 19`, `val_k3_exact >= 24`, `oof_k3_greedy >= 265`, `oof_sites_ge_baseline >= 6`):
- **`p_hgb12 + cont_box10`** (`#1` composite `0.74239`): `val K=1 = 24/27`, `val K=3 exact = 27/27`, `oof K=3 = 276/585`.
- **`p_rf18_softambig + cont_box10`** (`composite 0.70214`): `val K=1 = 21/27`, `val K=3 exact = 27/27`, `oof K=3 = 274/585`.
- Alongside diagnostic comparators: `baseline_rf18_lts`, `baseline_blend25_narrow_lts`, `baseline_archive_lts`, `expA_rf18_cont_box10`, `expB_hgb18_lts`, `expD_logit_blend25_cont_box10`.

---

## 2. Single Locked Retrospective Replay Results (Experiment G)

Source evidence: [frozen_replay_comparison.csv](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/frozen_replay_comparison.csv) & [frozen_replay_by_site.csv](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/frozen_replay_by_site.csv).

| Frozen Arm (`Model + Spatial Policy`) | Primary (`5m@0`, `1p, K=3, tol=5`) | Primary Exact | `5m` Origin Range (`o=0, 1, 2, 2.5, 3.5`) | `2.5m@0 / 2.5m@1.25` | `10m@0` | `tol = 10 m` | `tol = 15 m` | `2` Passes (`tol=5m`, `81` pairs) | Primary MAE (`m`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline_archive_lts` | `44/81` (`54.3%`) | `44/81` | `37..46` (`9` swing) | `49 / 50` (`51` ex) | `26/81` | `49/81` | **`55/81`** | `43/81` (`53.1%`) | `2.262` |
| `baseline_blend25_narrow_lts` | `44/81` (`54.3%`) | `44/81` | `36..44` (`8` swing) | `41 / 47` | **`31/81`** | `45/81` | `50/81` | `50/81` (`61.7%`) | `2.172` |
| **`baseline_rf18_lts`** (IEEE Ref) | `47/81` (`58.0%`) | `47/81` | `33..47` (`14` swing!) | `41 / 46` | `27/81` | `48/81` | `51/81` | `54/81` (`66.7%`) | **`2.117`** |
| `expB_hgb18_lts` (`5 m` binned) | `39/81` (`48.1%`) | `39/81` | `33..48` (`15` swing!) | `42 / 45` | `24/81` | `48/81` | `51/81` | `36/81` (`44.4%`) | `2.709` |
| **`expA_rf18_cont_box10`** (Spatial fix only) | `47/81` (`58.0%`) | `45/81` | **`47..47` (`0` swing!)** | *(gridless)* | *(gridless)* | `47/81` | `49/81` | `58/81` (`71.6%`) | `2.581` |
| **`dev_winner_p_hgb12_cont_box10`** (`12`-feat HGB) | `48/81` (`59.3%`) | `45/81` | **`48..48` (`0` swing!)** | *(gridless)* | *(gridless)* | **`54/81`** | **`54/81`** | `54/81` (`66.7%`) | `2.578` |
| **`expD_logit_blend25_cont_box10`** | `49/81` (`60.5%`) | `47/81` | **`49..49` (`0` swing!)** | *(gridless)* | *(gridless)* | `50/81` | `53/81` | **`60/81` (`74.1%`)** | `2.542` |
| **`dev_winner_p_rf18_softambig_cont_box10`** | **`50/81` (`61.7%`)** | **`48/81`** | **`50..50` (`0` swing!)** | *(gridless)* | *(gridless)* | `52/81` | **`55/81`** | `56/81` (`69.1%`) | `2.705` |

---

## 3. Compute Resource & Environment Ledger

| Phase / Script | Elapsed Time | Hardware Used | Peak / Logged GPU Telemetry | Complexity / Node Counts | Input / Verification Integrity |
| --- | --- | --- | --- | --- | --- |
| Cache + Rescored Checkpoints (`build_diagnosis_cache.py`) | `48.64 s` (`15.63 s` waveforms) | RTX 5070 Laptop GPU + 1-thread BLAS | Python `3.11.17`, PyTorch `2.11.0+cu128`, VRAM `515 / 8151 MiB` | `18,775` windows, `20` runs verified | Verified in [lineage.json](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/lineage.json) & [cache_verification.json](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/cache_verification.json) |
| Phases A–C (`run_phase_abc_localization.py`) | `277.33 s` | CPU (`OMP=1`) | — | `450` grid rows, `176` subgrid rows | Reproduces `47 / 44 / 44` exactly |
| Phases E–F (`run_phase_ef_fusion_ranking.py`) | `101.00 s` | CPU (`OMP=1`) | — | `72` fusion dev rows, `9` oracle rows | — |
| Phases D–G–I (`run_phase_dgi_features_labels.py`) | `332.49 s` | CPU + RTX 5070 (`shallow_mlp_18`) | VRAM `515 MiB` used / `7377 MiB` free (`54 °C`) | `rf_18: 28,709` nodes (`0.306s` fit / `0.0242s` inf) vs `hist_gb_18: 3,650` nodes (`0.671s` / `0.0015s`) vs `shallow_mlp_18: 1,217` params | [phase_dgi_summary.json](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/phase_dgi_summary.json) |
| Phases J–K (`run_phase_jk_experiment_ladder.py`) | `375.94 s` | CPU (`OMP=1`) | VRAM `334 MiB` used / `7558 MiB` free (`43 °C`) | `29` dev configs + `8` locked replay arms (`76` rows) | [phase_jk_summary.json](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/phase_jk_summary.json) |
