# PCMC Data Leakage & Held-Out Exposure Audit (`Phase J/K Audit`)

## 1. Strict Information Isolation Invariants
Every parameter, weight, scaling quantile, shift, and model choice in the PCMC pipeline is strictly partitioned to prevent site, target, or test leakage:

| Component | Allowed Scope During Fitting | Test Target Usage | Verification / Test Guard |
|---|---|---|---|
| **Base RF18 Ensembles (`ens9`, `perm5`)** | Outer-train split (`tr_full`) for `val`/`test`; complementary `inner_fold = (3 - k)` for OOF (`eval_k`) | **Zero** | Bitwise `3.33e-16` match to `CPRR-0` on canonical column order |
| **Soft-Ambiguity Mask `(6, 10] m`** | Filtered to `valid_sites` present in current training split (`sites_tr`) only | **Zero** | Asserted in `pcmc.stability.fit_rf18_configurable` |
| **GPS / Timing Registration (`Phase B`)** | Unlabeled `AtoB` vs `BtoA` score correlation on outer train (`B1`); rejected `train_dx`/`train_dt` (`B2/B3`) on DEV | **Zero** | Rejected noisy supervised shifts prior to freeze |
| **Speed Detrend Slopes (`Phase E`)** | Linear OLS fit of `phys_mad_no2(v)` strictly on `eligible_supervised & (label == 0)` train windows | **Zero** | Verified in `test_pcmc.py::test_zero_leakage_speed_fit_ignores_positives` |
| **Scale & Feature Normalization (`p10–p90`)** | Computed exclusively on `pk_oo` (complementary inner fold `3 - k` for OOF; outer-train for Val/Test) | **Zero** | Evaluated identically inside each split loop |
| **Self-Supervised Probe (`Phase G`)** | Unlabeled masked reconstruction on `outer_train` waveforms only; rejected after DEV negative result | **Zero** | Excluded (`uses_ssl == 0`) by pre-registered freeze |
| **Coordinate Refinements & Peak Extraction** | Target-blind score-squared local centroid `±2.5 m` inside `support_components` `[comp_min, comp_max]` | **Zero** | Gap isolation & deduplication checked in `test_pcmc.py` |
| **Pre-Registered Freeze & Single Test Replay** | Frozen `PCMC-2_perm5_base` written to `configs/pcmc_frozen_model.json` **before** `--part test` ran | **Exactly 1 Exposure** | Recorded as `test_exposure_count == 1` in `evidence/phase_k_replay_telemetry.json` |

---

## 2. Explicit Separation of Nondeployable Oracles
`Phase D` (`CONSTRAINED_ORACLE_HEADROOM.md`) and `Phase K` (`evidence/frozen_pcmc_oracle_bounds.csv`) strictly separate **Tier 1 candidate availability** and **Tier 2 constrained combinatorial optima (`[NONDEPLOYABLE]`)** from **Tier 3 label-blind operational recovery**, preventing oracle candidate counts from being misread as deployable inspection performance.
