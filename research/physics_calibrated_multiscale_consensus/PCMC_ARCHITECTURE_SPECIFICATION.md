# PCMC Architecture Specification

## 1. Design Motivation (Root-Cause Synthesis from Phases A–G)
Across Phases A–G, seven diagnostic findings isolate what actually improves physical referral quality vs what degrades it:
1. **Window AUC != Referral Recovery:** Neural complexity (`SSL` or `TCN`) did not beat `ROBUST18` under `K=3`, `>20 m` budget constraints (`Phase G`).
2. **Single-RF Permutation Lottery (`Phase C`):** `max_features="sqrt"` in a single `128`-tree RF introduces `mean_std = 0.0204` (`max_diff = 0.218`) probability swing when columns are reordered; ensembling across multiple column permutations or seeds slashes fold-seed volatility by `~30%` and raises DEV OOF (`278 -> 282–286/585`).
3. **Direction & Clock Registration (`Phase B`):** Unlabeled `AtoB` vs `BtoA` score-map correlation (`r = 0.90–0.96`) rules out a large global directional registration bias (`<= 0.5–1.0 m`), whereas training-site-fitted spatial/temporal shifts overfit multi-meter per-pass scatter (`IQR = 4–10 m`) and harm OOF MAE (`1.93 -> 2.20 m`).
4. **Peak-Height Anchoring & Multi-Scale Splitting (`Phase D`):** `53–70%` of defects split into `>=2` peaks at `box5`, making `box10` + `2.5 m` centroid refinement essential for plateau stability while gentle multi-scale persistence (`F1_ms_pers_weighted`) lifts `val_k1` (`21 -> 22/27`) and tightens MAE. Crucially, anchoring candidate utility on **peak height (`probability`)** rather than flattened shifted-grid lookup preserves sharp peak discrimination!
5. **Physical Transfer & Speed/Engine Nuisance (`Phases E–F`):** Track vibration RMS/MAD scales `+53–73%` with speed (`20 -> 27.5 km/h`), whereas `Ch2` (Front Axle) stays speed-invariant near `~0.355 g` (engine noise) and coherent in `< 2%` of events. Genuine track discontinuities amplify clean channels (`Ch1, Ch3, Ch4, Body`) simultaneously (`>= 1.15x` `[15, 45] m` annulus) and spike `250–450 Hz` bogie PSD by `3.44x`.

---

## 2. Modular Stage Pipeline
`PCMC` transforms raw 6-channel `2 kHz` vibration streams and GNSS trajectories through five deterministic, target-free operational stages:

1. **Stage 1 — Soft-Ambiguity Stabilized Base Detector (`model_training/pcmc/stability.py`):**
   - Extracts `ROBUST18` features (`IQR, MAD, Spectral Entropy` across `Ch1..6`) with `(6, 10] m` `w=0.5` soft-ambiguity supervision strictly on outer-train valid sites.
   - Replaces single-ordering `128`-tree RFs with a stabilized `M`-member ensemble (`M=9` seeds `rf18_ens9` = `1152` trees, OR `M=5` explicit column permutations `rf18_perm5` = `640` trees), eliminating ordering sensitivity cleanly.
2. **Stage 2 — Gap-Isolated Continuous Scale Space & Centroid Extraction (`model_training/pcmc/multiscale.py`):**
   - Applies `_local_scores(..., raw_weight=0.5)` and builds aligned `box` continuous maps (`r ∈ {0, 3, 5, 10, 15} m`) on a `0.5 m` grid strictly inside connected observed support components (`support_components`).
   - Extracts `local_max` peaks (`box10`, plateau midpoint), computes score-squared `±2.5 m` sub-grid centroid `cx`, preserves **peak height `p_peak`** (not weakened lookup), and tracks label-blind cross-scale persistence `P(c)` & `core_pers_cnt ∈ {0..3}` across `{3, 5, 10} m`.
3. **Stage 3 — Speed-Detrended Multi-Channel Physical Calibration (`model_training/pcmc/physics.py`):**
   - Fits linear background trend `mad_no2(v)` strictly on outer-train `label == 0` windows.
   - Around each candidate `cx ± 5 m` vs `[15, 45] m` local annulus within the same traversal:
     - Computes `cphys_mad_spd_ratio` (speed-normalized non-`Ch2` MAD ratio),
     - Computes `cphys_active_clean_ch_count` (`# of {Ch1_FBogie, Ch3_BBogie, Ch4_BAxle, RMS_Body}` exceeding `1.15x` annulus median),
     - Computes `cphys_b250_max` (`250–450 Hz` bogie PSD peak) and `Ch2` isolation nuisance penalty (`cphys_ch2_excess_rel`).
   - Normalizes continuous physics terms exclusively using **outer-train p10–p90 quantiles**.
4. **Stage 4 — Zero-Overfit Transparent Candidate Utility (`score_transparent_physics_rule`):**
   - Combines multi-scale persistence-weighted peak utility with calibrated physical coincidence bonus (`F2_ms_plus_coincidence` / `F3_ms_plus_hf_bogie_calib`) using fixed physical constants without fitting 40-feature GBDTs on 4–5 training sites.
5. **Stage 5 — Constrained Physical Referral Selection (`model_training/pcmc/core.py`):**
   - Runs strictly `>20.0 m` NMS greedy or exact additive selection (`budget=3`) on deduplicated peak candidates with attached `support_scaffold`.
