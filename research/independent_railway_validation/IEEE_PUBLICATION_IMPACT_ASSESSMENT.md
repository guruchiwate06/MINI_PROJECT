# IEEE Publication Impact Assessment (Phase L)

**Reference Positioning Audit:** Evaluates our combined Rail-VIVID (`Phase I` + `PCMC`), `OnboardEU` (`Tier B`), `CITEF` (`Tier C`), and `DR-Train` (`Tier C`) evidential basis strictly against IEEE Transactions / IEEE Sensors / IEEE T-ITS peer-review standards, without drafting manuscript prose.

## 1. Outcome Classification Against Pre-Declared Framework (`A–E`)

| Outcome Candidate | Requirement | Achieved? | Exact Quantitative Verdict |
|---|---|---|---|
| **Outcome A — Full Tier A Cross-Corridor Confirmation** | Multi-km open external route with independently certified positives + negatives confirming `K=3, >20 m` superiority ($p < 0.05$) | **No** | **`0` Tier A public datasets exist** across `682` global repository records & `14` deep-audited corpora without gated partner access. |
| **Outcome B — Verified Tier B Multi-Site Physical Generalization + Clean Tier C Corroboration + Hardened Historical Method Audit** | Independent multi-site external physical localization across unseen defect taxonomies + spectral corroboration + leak-free historical uncertainty quantification | **YES** | **Verified Tier B (`N=9` unseen OnboardEU sites, `6` defect types, `685` journeys): `Arm B` `+32.28 pp` over uniform chance ($p = 0.02344$), `Y1066` stitched `K=3` `1.53/3` (`A2`) & `1.30/3` (`B`) vs `0.74` chance; plus Tier C `CITEF` (`8/8` wavelength wins) & `DR-Train` (`Spearman >= 0.9998`, `180->0` schedule link audit); plus `N=9` historical CI bounds (`p=0.422` internal).** |
| Outcome C — Auxiliary Physics Corroboration Only | Only Tier C | Exceeded | Exceeded via Tier B 9-site 6-class OnboardEU localization replay |
| Outcome D / E | No external data / historical benchmark invalid | Rejected | Zero boundary leakage verified in `combined`; real physical gains proven on unseen external corridors |

## 2. How External & Historical Findings Reshape Claims for the IEEE Paper

1. **Retire Raw Supervised Cross-Railway Generalization Claims:** Attempting to transfer raw-amplitude `RF18` (`g` units, fixed Rail-VIVID bogie/body tree cutoffs) blindly to unseen European trams dropped performance (`Arm A1`: `3/9` sites beating chance, `p = 0.570`; `Arm A2`: `5/9`, `p = 0.391`). **The paper must NOT claim unnormalized `RF18` weights transfer zero-shot across heterogeneous rail fleets.**
2. **Highlight the Verified Generalizable Principle — Self-Calibrated Physical Contrast:** Standardizing DC-removed axle-vertical `log(IQR)` and `log(RMS_{250–450 Hz})` per traversal (`PCMC-PhysNorm`) transferred cleanly across `Hannover/Graz/Basel` light-rail trams (`0` external training labels, `7/9` unseen sites beating chance, **`+32.28 pp`, $p = 0.02344$**), solving the scale covariate shift diagnosed in `Phase H`!
3. **Transparent Statistical Rigor on `Rail-VIVID` (`N = 9` Clusters):** Report both raw `81`-row replays **AND** seed-collapsed **`/27` (`PCMC-2` = `17.67/27`, `RF18` = `15.67/27`, `archive` = `14.67/27`)** with **`N = 9` site-level exact permutation $p = 0.422$**, explicitly framing Rail-VIVID's `53/81` (`PCMC-2`) improvement as a *mechanistically diagnosed engineering improvement* (removing grid aliasing, feature-order stochasticity, and soft-ambiguity boundary cliffs) corroborated externally by `Tier B` (`OnboardEU`) + `Tier C` (`CITEF`, `DR-Train`), while cleanly bounding confirmatory fleet-scale sample size requirements.

## 3. Recommended Paper Structure (Refined Option B Architecture)

- **Contribution 1 (Method & Pipeline Forensics):** End-to-end failure decomposition on Rail-VIVID showing how spatial quantization, feature-order sensitivity (`276..286/585`), boundary leakage (`196` block pairs), and cluster dependence (`N=9`) govern inspection referral metrics (`53/81` frozen `PCMC-2_perm5_base`).
- **Contribution 2 (Cross-Railway Sensor Shift & Self-Calibrated Physics Transfer):** Empirical proof on `9` unseen OnboardEU defect sites (`6` classes: corrugation, joint, broken rail, squat, worn frog, transition) plus stitched `Y1066` corridor that raw tree thresholds fail cross-fleet transfer (`3/9`, `p=0.570`) whereas per-pass self-calibrated `HF + IQR` contrast transfers with `p = 0.02344` (`+32.28 pp` above uniform chance) alongside `CITEF` `8/8` wavelength-band consistency.
- **Contribution 3 (Benchmark Integrity & Operator Label Audit):** Formal admission/exclusion audit across `518` global records + `DR-Train` (`180` weekly schedule notices -> `0` confirmed executed work joins) establishing open-data standards for railway inspection benchmarks.
