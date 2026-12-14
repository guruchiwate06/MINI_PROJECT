# Research state and evidence freeze

This document freezes the cryptographic lineage, split topology, verified baseline parity, and compute environment used across Phases A–L of the deep investigation on branch `research/rail-vivid-deep-diagnosis` (branched cleanly from `research/track-ot-v2-temporal-repair` at `7f66bbfcaf6a56b1cf7bee6873a403d1667732b0`).

## 1. Environment and cryptographic source lineage

Verified by [build_diagnosis_cache.py](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/scripts/build_diagnosis_cache.py), recorded in [lineage.json](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/lineage.json), and cross-checked against [cache_verification.json](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/cache_verification.json):

- **Compute & runtime:** NVIDIA GeForce RTX 5070 Laptop GPU (`8,151 MiB` total VRAM, `7,487 MiB` free at idle), `Python 3.11.17` (`track_ot_v2_venv`), `torch 2.11.0+cu128`, `CUDA 12.8`, deterministic mode (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `OMP=OPENBLAS=MKL=1`).
- **Prepared Rail-VIVID inputs:**
  - `READY.json`: `1194ba6f5d7dc85ddb14f3c47fca29e3f3f7672032b9efab358f33b13c306aaa`
  - `waveform_lineage.json`: `469a706a2934d995edba34fdd7a5a7cd2a686beac391b5270c4acd3bdd23d817` (`20/20` run `acceleration.npy` files verified)
  - `sites.csv`: `c7e079898333d7952a9eddfa9133081031da691dd20cd7ccd578f4b0f1ef7242` (`9` documented physical sites)
  - `windows.csv`: `20cdefe75706a689814b538860cb58ce70a31b126cd1903d729171cdb4d977ae` (`18,775` windows across `20` runs)
  - `statistics/features.csv`: `a0e85f789c94f3f81bba6c74b4bfc0475d1b15dc7b521594a92647127824eb18` (`66` original features)
- **Frozen neural checkpoints:** `36` outer repair snapshots (`narrow_weighted_e8`, `historical_weighted_e8`, `compact_bce_e8`, `compact_weighted_e8`) and `36` `oof_fusion` inner checkpoints (`inner{0..3}_e8.pt`), all SHA-256 hashed without retraining.

## 2. Structural audit of the three-fold evaluation protocol

Direct inspection of [split_audit.json](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/split_audit.json) reveals three structural properties essential to interpreting validation versus held-out outcomes:

| Fold | Train runs / windows / sites | Outer validation runs / windows / sites | Held-out test runs / windows / sites | Inner OOF partitions (`inner_partitions`) |
| --- | --- | --- | --- | --- |
| 1 | `13` runs, `7,897` rows (`454+` / `6,518-`), Sites `[5,6,7,8,9]` | `3` runs, `127` rows (`20+` / `65-`), **Site `[4]` only** | `3` runs, `680` rows (`57+` / `510-`), Sites `[1,2,3]` | 4 folds (`1,256`–`2,013` val rows), `1,366` rows purged at 20 m guard; covers Sites `[5..9]` |
| 2 | `13` runs, `5,402` rows (`454+` / `4,032-`), Sites `[1,2,3,8,9]` | `3` runs, `465` rows (`21+` / `404-`), **Site `[7]` only** | `3` runs, `800` rows (`56+` / `631-`), Sites `[4,5,6]` | 4 folds (`438`–`1,797` val rows); covers Sites `[1,2,3,8,9]` |
| 3 | `13` runs, `4,894` rows (`449+` / `3,544-`), Sites `[1,2,3,4,5]` | `3` runs, `493` rows (`22+` / `430-`), **Site `[6]` only** | `3` runs, `949` rows (`59+` / `769-`), Sites `[7,8,9]` | 4 folds (`364`–`1,500` val rows); covers Sites `[1..5]` |

1. **Same traversal pool across all folds:** Every fold shares the exact same `13` train runs (`unused = ["AtoB_22.5_4"]`), exact same `3` outer validation runs (`AtoB_20_3`, `BtoA_22.5_3`, `BtoA_27.5_3`), and exact same `3` held-out test runs (`AtoB_20_4`, `BtoA_25_4`, `BtoA_27.5_4`). Folds are disjoint across **spatial site groups**, not run dates.
2. **Outer validation `K=3` saturation mechanism:** Each outer validation fold contains only **1 documented site** (`Site 4`, `7`, or `6`). With budget `K=3` referrals per traversal, `greedy = 27/27` saturates because placing *any* of the 3 top peaks within `5 m` scores `1/1`. Evaluating `K=1` on outer validation (`18/27` baseline) and **multi-site `train_inner_oof` (`K=3`, `585` opportunities across 5 unseen-sector sites × 13 unseen-partition runs per fold)** unlocks unexposed development signal without touching held-out `test`.
3. **Inter-site spacing vs exclusion radius:** Across [sites.csv](file:///E:/Rail-VIVID_TrackOT_V2/railvivid_v1/sites.csv), the minimum separation between any two documented sites is `|349.647 - 295.230| = 54.42 m > 20.0 m`. True documented sites never mutually exclude one another under `REFERRAL_EXCLUSION_M = 20.0 m`; every spacing exclusion is triggered by a **competing false or displaced peak** capturing a site's `±20 m` exclusion neighborhood.

## 3. Exact parity verification of frozen starting baselines

Before running any new diagnostics, `build_diagnosis_cache.py` re-evaluated all cached models at the primary retrospective operating point (`1` traversal, `3` referrals, `5 m` grid, `0 m` origin, `5 m` tolerance, `> 20 m` spacing) and confirmed bit-for-bit agreement with `7f66bbf` (`status = PASSED` in `cache_verification.json`):

| Arm | Spatial processing | Greedy hits / 81 | Exact hits / 81 |
| --- | --- | ---: | ---: |
| `rf18` (IQR, MAD, Welch entropy) | `local_then_smooth` | **47** | **47** |
| `blend25_narrow` (`0.75 * rf18 + 0.25 * narrow_e8`) | `local_then_smooth` | **44** | **44** |
| `archive_local_then_smooth` (historic RF+TCN) | `local_then_smooth` | **44** | **44** |
| `rf66` (original 66 summary stats) | `local_then_smooth` | **42** | **42** |
| `archive_blend_local_mean` | `local_mean` | **42** | **42** |
| `rf84` (union 66 + 18) | `local_then_smooth` | **41** | **41** |
| `archive_full` (original TRACK-OT++) | `mean` | **10** | **14** |
