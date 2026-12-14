# Cross-Channel Consistency Study (`Phase E5`)

## 1. Class 230 Mechanical Isolation Architecture
Using Table 1 (`10.1038/s41597-026-07555-y`):
- **Unsprung axles:** `Ch2` Front Axle (engine noise noted), `Ch4` Back Axle.
- **Primary-suspended bogies:** `Ch1` Front Bogie, `Ch3` Back Bogie.
- **Secondary-suspended carbody:** `Ch5` Front Body, `Ch6` Middle Body.

---

## 2. Empirical Channel Separation (`evidence/phase_e_physics_response_dev.csv` & `phase_b_multichannel_timing_summary.csv`)

| Channel / Transfer Ratio | `train_pos` Median | `train_neg` Median | Pos / Neg Ratio | Fold 1 DEV Window AUC | Mechanical Interpretation |
|---|---:|---:|---:|---:|---|
| `phys_rms_ch1_fbogie` | 0.23927 g | 0.22689 g | 1.0545x | 0.5353 (+) | Primary bogie impact response |
| `phys_rms_ch3_bbogie` | 0.33427 g | 0.30465 g | 1.0972x | 0.5445 (+) | Stronger clean back-bogie response |
| `phys_rms_ch4_baxle` | **0.61187 g** | **0.59491 g** | 1.0285x | 0.5169 (+) | Highest overall RMS amplitude (unsprung wheelset) |
| `phys_rms_ch2_faxle` | 0.36014 g | 0.35601 g | 1.0116x | — | Masked by speed-invariant traction/engine vibration |
| `phys_rms_body` (`Ch5/6`) | **0.01897 g** | **0.01992 g** | **0.9525x** | 0.5336 (-) | Double-isolated carbody is **`~16x` quieter** and slightly *drops* at high-freq point joints |
| **`phys_bogie_to_body_rms`** | **14.7708** | **11.8398** | **1.2476x** | **0.6165 (+)** | True track discontinuities amplify bogie vibration **without proportionally driving the sprung carbody**, elevating bogie/body transfer ratio `+25%`. |
| `phys_back_axle_to_bogie` | 1.5363 | 1.7229 | 0.8917x | 0.6275 (-) | Defect impulses broaden bogie frame bounce (`+9.7%` Ch3 RMS vs `+2.9%` Ch4 RMS), dropping raw axle/bogie RMS ratio slightly. |

---

## 3. Coincidence Rules Validated from Cross-Channel Physics
Combined with Phase B cross-correlation (`Ch3_BBogie <-> Ch4_BAxle` coherent at `0–1 ms` across `93` training + `58` unlabeled events; `Ch1 <-> Ch2` coherent in `< 2%`):
1. **Clean Track Event Signature:** Simultaneous local annulus excess (`>= 1.15x` `[15, 45] m` median) across **`{Ch1 Front Bogie, Ch3 Back Bogie, Ch4 Back Axle}`**, reinforced by high **`Ch1/Ch3` bogie-to-carbody (`Ch5/Ch6`) RMS ratio** (`14.77` vs `11.84`) and **`250–450 Hz` bogie PSD spike (`3.44x`)**.
2. **Nuisance / Artifact Signature:** Localized `Ch2` elevation unsupported by `Ch4` or bogie channels, OR low-frequency carbody motion (`Ch5/Ch6`, `5–30 Hz`) unaccompanied by bogie high-frequency excitation.
