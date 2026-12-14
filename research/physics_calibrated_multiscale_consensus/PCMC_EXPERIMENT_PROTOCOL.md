# PCMC Experiment Protocol & Pre-Registered Freeze Rule (`Phase J Pre-Test Gate`)

## 1. Separation of Development (`DEV`) and Retrospective Held-Out Evaluation (`Phase K`)
To preserve strict separation between methodology design and evaluation:
1. **No test-target optimization:** All architectural components, detector stabilization sizes (`M=5` perm, `M=9` seed), multi-scale persistence rules, physical transfer weights, and train p10–p90 / speed slopes were derived and compared **exclusively on `train_inner_oof` (`585` site-traversal opportunities)** and **`outer_val` (`27` opportunities)**.
2. **Pre-registered selection criterion before test access:**
   - Candidate arms in the DEV ladder (`PCMC-0..7`, `evidence/phase_j_dev_ladder.csv`) are executed strictly via `run_pcmc_phase_jk_replay.py --part dev`.
   - Eligible arms MUST satisfy ALL three DEV quality & stability gates:
     - `val_k1_hits >= 21` (matches or exceeds CPRR reference on single-referral validation prioritization),
     - `val_k3_greedy == 27` (preserves full validation saturation),
     - `oof_fold_seed_std <= 0.046` (proves verified reduction in cross-fold-seed variance vs single-seed RF's `0.0578`).
   - Among eligible arms, selection maximizes lexicographically: **`(oof_k3_greedy, val_k1_hits, val_k3_exact, -oof_k3_mae_m)`**.
3. **Single Locked Replay (`--part test`):**
   - Once `--part dev` writes `configs/pcmc_frozen_model.json` cleanly, `--part test` runs **EXACTLY ONCE** (`test_exposure_count == 1`), computing primary `1-pass K=3 tol=5m` greedy/exact recovery, both own-matched and common-matched MAE against `PCMC-0_ref50`, secondary workloads (`K=1`, `K=5`, `tol=10/15`, `2-pass`, `3-pass`), LOSO (`excl_site_1..9`), strata (`speed`, `direction`, `seed`, `fold`), coordinate perturbations (`±1.0 m`, `±2.5 m`, origins), and test-side 3-tier nondeployable oracle headroom.
   - Zero edits to hyperparameters, weights, or model selection are permitted after `test` execution begins.
