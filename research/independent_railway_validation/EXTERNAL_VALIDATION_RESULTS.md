# External Validation Results (Phase K)

**Protocol Reference:** [FROZEN_EXTERNAL_VALIDATION_PROTOCOL.md](FROZEN_EXTERNAL_VALIDATION_PROTOCOL.md)  
**Freeze Configuration:** [external_freeze.json](configs/external_freeze.json) (`script_sha256: 02ca14e60ef4dd46aa6799cf3599d451be7ed408a7bd574d8384c18dd4aaafea`)  
**Execution Status:** **Single locked held-out replay completed (`477.76 s`, zero post-exposure tuning)**  
**Machine-Readable Evidence:** [external_validation_results.json](evidence/external_validation_results.json), [external_validation_by_site.csv](evidence/external_validation_by_site.csv)

---

## 1. Cross-Railway Generalization Summary (`N = 9` Unseen OnboardEU Tier-B Sites)

Evaluated strictly once across `9` unseen physical irregularity locations spanning all six documented taxonomies (`685` speed-gated valid journeys total: `80` evenly spaced passes per site except `45` on `X1666_175050` which contains `45` total passes):

| Frozen Model Arm | Site-Mean Window AUC (`Min..Max`) | Site-Mean Top-1 Hit Rate (%) | Uniform Analytical Chance (%) | Mean Enrichment Over Chance (`pp`) | Sites Beating Chance (`/9`) | Exact Sign-Flip $p$ vs Chance (`N=9`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Arm_A1_PCMC2_6ch`** (Direct 6-ch frozen `RF18` stress test) | `0.6152` (`0.2245..0.9506`) | `20.93%` | `14.73%` | `+6.20 pp` | `3 / 9` | `0.57031` |
| **`Arm_A2_RF_Axle_Ch4`** (Matched `Ch4` axle-vertical `RF`) | `0.6525` (`0.4174..0.8096`) | `22.69%` | `14.73%` | `+7.96 pp` | `5 / 9` | `0.39062` |
| **`Arm_B_PCMC_PhysNorm`** (**Per-pass self-calibrated PCMC physics**) | **`0.7065`** (`0.4128..0.9643`) | **`47.01%`** | `14.73%` | **`+32.28 pp`** | **`7 / 9`** | **`0.02344`** |

### Core Comparative Finding Across Railways

1. **Direct Supervised Magnitude Transfer Fails Under Scale & Channel Shift (`Arm A1`, $p = 0.570$):** Freezing unnormalized Rail-VIVID tree thresholds on `g` units and mapping `L/R` vertical axle-boxes into 6 station-specific bogie/body slots only beat uniform chance on `3/9` external sites (`+6.20 pp`), despite reasonable within-pass correlation at high-amplitude corrugation/frog sites (`0.88–0.95` AUC).
2. **Matched Unsprung Sensor Geometry Improves Ranking (`Arm A2`, `5/9` sites):** Restricting supervised splits strictly to the matching vertical axle channel (`Ch4`) improved mean AUC (`0.6152 -> 0.6525`) and outperformed `Arm A1` on joint continuity (`Y1066`), yet absolute amplitude thresholds still missed quieter external squats (`Y596_4325050`: `5.0%` hit) and broken rails (`X1666`: `26.7%` hit vs `34.8%` chance).
3. **Target-Free Physics Calibration Transfers With $p = 0.0234$ Site-Level Significance (`Arm B`):** Standardizing `log(IQR_vz)` and `log(RMS_{250-450 Hz})` robustly *within each traversal* eliminates train-speed/vehicle-mass amplitude offsets without reading external labels, boosting unseen Top-1 localization to **`47.01%`** (`+32.28 pp` over exact per-journey uniform chance, beating chance at `7/9` physical sites, exact two-sided permutation $p = 0.02344$).

---

## 2. Per-Site Breakdown Across All 6 Defect Taxonomies

| Site (`OnboardEU 16980643`) | Defect Class | $N_{\text{valid}}$ | Uniform Chance | `Arm A1` Top-1 / AUC | `Arm A2` Top-1 / AUC | `Arm B` Top-1 / AUC | `Arm B` Contrast (`p90/med`) & Med $|\Delta x|$ |
|---|---|---:|---:|---:|---:|---:|---|
| `Y27_1545050` | Corrugation (`9m`) | 80 | `11.66%` | **`67.5%`** / `0.903` | `7.5%` / `0.717` | `45.0%` / `0.588` | `4.06×` / `34.25 m` |
| `Y457_545050` | Corrugation (`14m`) | 80 | `16.12%` | `5.0%` / `0.884` | **`77.5%`** / `0.810` | `42.5%` / `0.894` | `12.01×` / `19.50 m` |
| `X1666_175050` | Broken rail (`2 spots, 13.3m`) | 45 | `34.78%` | `13.3%` / `0.469` | `26.7%` / `0.423` | **`95.6%`** / `0.583` | `8.05×` / `11.00 m` |
| `Y1066_1475050` | Rail joint (`corridor A`) | 80 | `11.62%` | `0.0%` / `0.301` | **`12.5%`** / **`0.782`** | `0.0%` / `0.616` | `7.06×` / **`15.00 m`** *(sees joint B)* |
| `Y1066_1625050` | Rail joint (`corridor B`) | 80 | `11.68%` | `45.0%` / `0.723` | `13.8%` / `0.770` | **`93.8%`** / **`0.964`** | `8.54×` / **`1.00 m`** |
| `Y1066_1765050` | Rail joint (`corridor C`) | 80 | `11.68%` | `0.0%` / `0.476` | `0.0%` / `0.417` | `0.0%` / `0.507` | `3.67×` / **`14.50 m`** *(sees joint B)* |
| `Y43_15050` | Worn frog (turnout) | 80 | `11.67%` | **`57.5%`** / **`0.951`** | `36.3%` / `0.793` | `28.8%` / `0.882` | `41.37×` / `6.00 m` |
| `Y596_4325050` | Squat | 80 | `11.67%` | `0.0%` / `0.606` | `5.0%` / `0.721` | **`88.8%`** / **`0.911`** | `24.23×` / `1.75 m` |
| `Y42_235050` | Slab-ballast transition | 80 | `11.67%` | `0.0%` / `0.225` | `25.0%` / `0.440` | **`28.8%`** / `0.413` | `1.73×` / `31.00 m` |

### Physical Diagnosis of Failures on the `2 / 9` Losing Excerpts (`Y1066_147` & `Y1066_176`)

Remarkably, the **only `2` sites where `Arm_B` fell below uniform chance (`0.0%` Top-1)** are `Y1066_1475050` and `Y1066_1765050` — where median absolute peak errors are **`15.00 m`** and **`14.50 m`**, matching the exact documented track spacing to the adjacent, stronger joint **`Y1066_1625050`** inside the `±50 m` snippet window (`7.06×` and `3.67×` peak contrast still remain positive)!

---

## 3. Continuous Stitched `Y1066` 3-Joint Corridor Check (`K = 3`, `tol = 5 m`, `spacing > 10 m`)

Aligning `Y1066_1475050`, `Y1066_1625050`, and `Y1066_1765050` on `47` shared train runs using `unixtime_seconds` and run median speed (`141` joint referral opportunities along the stitched corridor):
- **Matched Axle-Vertical `Arm_A2_RF_Axle_Ch4`:** **`72 / 141` (`51.1%`, mean `1.532 / 3` hits per pass)** vs approximate uniform `K=3` expectation `0.735 / 3` (`>2×` chance).
- **Self-Calibrated `Arm_B_PCMC_PhysNorm`:** **`61 / 141` (`43.3%`, mean `1.298 / 3` hits per pass)** vs `0.735 / 3` chance.

## 4. Tier C Auxiliary Physical Corroboration (`CITEF` & `DR-Train`)

- **CITEF (`16569018`, `4` speeds `40–75 km/h`):** [spatial_contrasts.csv](../../model_training/rail_care/evidence/phase2_citef_wavelength_full/spatial_contrasts.csv) independently verified **`8 / 8`** speed–interval cells (`A`: `4855–4914 m`, `B`: `5239–5326 m`) showing higher `24–34 mm` spatial corrugation ratio (`1.119–4.966×`) than broadband RMS (`0.859–3.729×`) and `40–60 mm` control (`0.535–1.113×`).
- **DR-Train (`5816232`, `6,170` duplicate-clean traversals):** Unsupervised robust amplitude (`Spearman = 0.99996`, top-decile overlap `1.000`) and spectral stability (`Spearman = 0.99988`, top-decile overlap `1.000`) remain invariant under leakage cleanup across `500` draws.
