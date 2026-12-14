# Final Independent Validation Verdict (Phase L)

**Campaign Status:** **COMPLETE — VERIFIED & FROZEN**  
**Branch:** `research/independent-railway-validation` (branched cleanly from PCMC `503eb69`)  
**Decision:** **VALIDATED UNDER OUTCOME B — TIER B MULTI-SITE EXTERNAL PHYSICAL VALIDATION + TIER C SPECTRAL & STABILITY CORROBORATION (NO TIER A PUBLIC CORRIDOR EXISTS OPENLY)**

---

## 1. Executive Summary of Evidence Established

1. **Exhaustive Global Search (`Phases B–E, G`):**
   - Queried Zenodo, Figshare, Harvard Dataverse, 4TU.ResearchData, Mendeley Data, GitHub, and railway literature (`682` raw / `518` unique records -> `341` railway-domain entries + `14` curated corpora audited in detail; `41` external files downloaded and MD5/SHA-256 verified totaling `>3.4 GB`).
   - **Finding on Tier A Availability:** **Zero** openly downloadable datasets worldwide combine multi-km continuous multi-kHz onboard vibration, synchronized meter-level geometry/GNSS, and an independently surveyed corridor defect inventory including certified negative zones without author requests or NDA restrictions.

2. **Tier B Discovery & Single-Shot Held-Out Replay (`OnboardEU 16980643`, `Phases D, F, H, J, K`):**
   - Identified and downloaded `10` HDF5 locations (`3.212 GB`, `4000.0 Hz`, `0` NaNs across sampled QC, `CC-BY-4.0`) covering **all 6 documented defect taxonomies** plus overlapping corridor slices (`Y1066` 3-joint stitched corridor verified via shared UNIX timestamps).
   - **Pre-registered Zero-Leakage Protocol (`FROZEN_EXTERNAL_VALIDATION_PROTOCOL.md`):** Froze all Rail-VIVID models and preprocessing (`4000 -> 2000 Hz`, `500 Hz` LPF, `m/s^2 -> g`, DC removal, `speed >= 1.5 m/s` standstill gate) strictly before opening any of the `9` unseen evaluation `.h5` files (`685` speed-valid journeys).
   - **Key Scientific Results:**
     - Naive `6`-channel frozen `RF18` (`Arm_A1_PCMC2_6ch`): **`20.93%`** Top-1 vs `14.73%` uniform chance (`+6.20 pp`, `3/9` sites beating chance, exact $p = 0.57031$) — confirms raw tree magnitude & channel-slot covariate shift across fleets.
     - Matched unsprung vertical `RF_Axle_Ch4` (`Arm_A2`): **`22.69%`** Top-1 (`+7.96 pp`, `5/9` sites, $p = 0.39062$), and **`72 / 141` (`1.532 / 3`)** hits vs `0.735 / 3` chance on stitched 3-joint `Y1066`.
     - **Target-Free Per-Pass Calibrated Physics (`Arm_B_PCMC_PhysNorm`: `log(IQR)` + `log(RMS_{250–450 Hz})`):** **`47.01%`** Top-1 hit rate (**`+32.28 pp`** above uniform chance), **`0.7065`** mean AUC (up to `0.964` on `Y1066_162` joint and `0.911` on `Y596_432` squat; `95.6%` hit on `X1666` broken rail), **`7 / 9` sites beating chance (`p = 0.02344`)** — failing Top-1 only on `Y1066_147/176` where neighboring joint `Y1066_162` sits `14.5–15.0 m` away inside the same snippet.

3. **Tier C Physical & Benchmark Auditing (`CITEF`, `DR-Train`) + Historical Audit (`Phase I`):**
   - `CITEF (16569018)`: `8/8` pass-interval cells confirm `24–34 mm` spatial corrugation band superiority (`1.12–4.97×`) across `40–75 km/h`.
   - `DR-Train (5816232)`: Confirmed `0` verified work-completion joins across `180` distinct notices (`missing Region 4`, opaque MCOS headers) while establishing `6,170`-run unsupervised feature rank invariance (`Spearman >= 0.99988`).
   - Historical `Rail-VIVID`: Independently confirmed `0` leakage under `combined` (`3`-fold), reconciled `0.3056` vs `0.2815` (`720d1103`), exposed `5,119/5,119` (`100%`) duplicate `AtoB_22.5_4`/`3` images, and collapsed `81`-row benchmarks to `N = 27` `(run, site)` / `N = 9` site clusters (`PCMC-2` `17.67/27`, exact sign-flip $p = 0.4219$ vs archived `14.67/27`).

## 2. Final Verdict

- **Do NOT fabricate a Tier A claim** or overclaim uncalibrated `RF18` cross-fleet weight generalization (`p = 0.570`).
- **Proceed with Outcome B for the IEEE manuscript:** Present `Rail-VIVID` `PCMC-2` as the verified internal corridor benchmark (with explicit `N = 9` site-level CIs & mechanistic diagnostics), **paired with external Tier B `OnboardEU` (`N = 9` unseen multi-class sites, $p = 0.02344$ under per-pass physics calibration) + `Y1066` stitched corridor + Tier C `CITEF`/`DR-Train` audits** as defensible multi-railway physical validation.
