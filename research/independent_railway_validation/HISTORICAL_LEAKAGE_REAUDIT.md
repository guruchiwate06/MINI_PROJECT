# Historical Leakage Re-Audit (Phase I)

**Worktree / Branch:** `research/independent-railway-validation`  
**Audit Script:** `research/independent_railway_validation/scripts/run_historical_audit.py`  
**Machine-Readable Evidence:** `research/independent_railway_validation/evidence/historical_audit_summary.json`

## 1. Window-Level Split Index & Boundary Leakage Audit

We re-verified all five splitting schemes implemented in `model_training/src/evaluation/splitters.py` across the `18,775`-row canonical Rail-VIVID window table (`1,239` positive `<=6 m`, `2,501` buffer `(6 m, 18 m]` masked as `-1`, `15,035` negative `>18 m`, `9` physical anomaly sites, `20` traversal runs).

| Split Protocol | Partition Pair | $N_A$ | $N_B$ | Exact Index Overlaps | Shared Runs | Shared Positive Sites | Audit Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `random` | Train / Val | 10,579 | 2,441 | 3,109 | 20 | 9 | Window-boundary + traversal + site leakage |
| `random` | Train / Test | 10,579 | 3,254 | 4,161 | 20 | 9 | Window-boundary + traversal + site leakage |
| `random` | Val / Test | 2,441 | 3,254 | 941 | 20 | 9 | Window-boundary + traversal + site leakage |
| `block` | Train / Val | 10,615 | 2,392 | 150 | 20 | 9 | Block-boundary adjacency (`cumcount()//20` after masking `-1`) + site reuse |
| `block` | Train / Test | 10,615 | 3,267 | 196 | 20 | 9 | Block-boundary adjacency + site reuse |
| `block` | Val / Test | 2,392 | 3,267 | 47 | 20 | 9 | Block-boundary adjacency + site reuse |
| `run` | Train / Val | 10,701 | 2,446 | 0 | 0 | 9 | Run-isolated, **same 9 corridor sites in train and test** |
| `run` | Train / Test | 10,701 | 3,127 | 0 | 0 | 9 | Run-isolated, **same 9 corridor sites in train and test** |
| `spatial` | Train / Val | 6,751 | 3,295 | 20 | 20 | 0 | **1 window pair per traversal** touches Voronoi zone seam (`20` pairs) |
| `spatial` | Val / Test | 3,295 | 6,228 | 20 | 20 | 0 | **1 window pair per traversal** touches Voronoi zone seam (`20` pairs) |
| `combined` | Train / Test | 4,423 | 1,178 | 0 | 0 | 0 | Zero leakage; strict corridor × run holdout (`3` folds) |
| `purged_block` | Train / Val | 10,269 | 2,345 | 0 | 20 | 9 | Boundary-purged (`0` overlap), still shares runs & all 9 sites |
| `purged_block` | Train / Test | 10,269 | 3,267 | 0 | 20 | 9 | Boundary-purged (`0` overlap), still shares runs & all 9 sites |
| `purged_spatial` | Train / Val | 6,731 | 3,275 | 0 | 20 | 0 | Seam-purged (`0` overlap), site-isolated (`0` shared sites) |
| `purged_spatial` | Train / Test | 6,731 | 6,228 | 0 | 20 | 0 | Seam-purged (`0` overlap), site-isolated (`0` shared sites) |

### Key Conclusions on Window-Level Leakage

1. **Zero boundary overlap in the primary `combined` (`3`-fold) spatial-run benchmark:** `run_historical_audit.py` independently confirmed `0` overlapping window pairs, `0` shared runs, and `0` shared positive physical sites across all train/val/test pairs under `combined`.
2. **Legacy unpurged `block` and `spatial` window splits did contain boundary leakage:** Legacy `block` had `150 + 196 + 47 = 393` overlapping boundary pairs (`BlockGroupedWindowSplitter` grouped `20`-window blocks after dropping `-1` ambiguity windows), while unpurged `spatial` had `20` seam-straddling pairs per adjacent zone transition. Purged variants reduce boundary pair overlaps to `0`.
3. **Why physical corridor dependence still limits the `81`-opportunity denominator:** Even under `combined`, all three folds are evaluated on the **same 9 physical sites on one corridor** across repeated runs (`27` `(run, site)` pairs × `3` RF training seeds = `81` rows). Furthermore, all `9` sites have already been exposed repeatedly during retrospective diagnostics and pipeline selection across Phase V, V2 repair, Deep Diagnosis, CPRR, and PCMC.

## 2. Historical Camera-Stream Duplicate Audit

We re-verified `model_training/research_audit/evidence/cross_run_image_duplicates.json` and disk imagery:
- `AtoB_22.5_3`: `5,119` JPEG frames.
- `AtoB_22.5_4`: `5,119` JPEG frames.
- Shared filenames: `5,119` (`100.0%`).
- Identical file sizes and SHA-256 checksums across all sampled/logged shared frames: `5,119 / 5,119` (`100.0%`).
- Combined with `Acquisition.py` asynchronous polling drift (`~15 m` spatial offset relative to vibration timestamps, `0` physically validated multimodal frame-impact pairs), raw Rail-VIVID camera streams cannot provide unassisted ground-truth impact timestamps.

## 3. Reconciliation of Historical Baseline F1 (`0.3056` vs `0.2815`)

By inspecting git history (`git show 720d11031c16fabcd93b169d8e26b9765005cea3`):
- **`0.3056` F1 (`reports/baseline_results.md`, pre-`720d1103`):** Combined RF Vibration-Only scored `Precision = 0.3492`, `Recall = 0.2716`, `F1 = 0.3056`, `PR-AUC = 0.3474`, `ROC-AUC = 0.8862` under a static `0.50` probability threshold and legacy hardcoded latitude split.
- **`0.2815` F1 (`reports/evaluation_audit.md`, post-`720d1103`):** Switching to Voronoi spatial splitting with validation-set threshold tuning (`threshold = 0.5250`) changed Combined RF Vibration-Only to `Precision = 0.3519`, `Recall = 0.2346`, `F1 = 0.2815`, `PR-AUC = 0.3360`, `ROC-AUC = 0.9012`.
- Thus both values were accurately reported under two distinct commit states and thresholding/split regimes; they are reconciled without discrepancy.

## 4. RF18 Feature-Column Permutation Sensitivity (PCMC Phase C Verification)

From `research/physics_calibrated_multiscale_consensus/evidence/phase_c_feature_order_dev.csv`:
- `max_features=sqrt(4/18)` (`13` column permutations): development OOF `K=3` greedy hits ranged from **`276` to `286` / `585`**, with mean absolute window probability shift **`0.02324`**.
- `max_features=0.5(9/18)` (`4` orders): OOF hits **`278` to `283`**, mean probability shift **`0.03700`**.
- `max_features=1.0(18/18)` (`4` orders): OOF hits **`276` to `278`**, mean probability shift **`0.05375`**.

Random Forest `max_features` subsample tie-breaking induces measurable stochastic sensitivity on single-seed `RF18` (`PCMC-2_perm5_base` removes ordering dependence via 5-permutation averaging, reaching `53/81` vs `50/81`).
