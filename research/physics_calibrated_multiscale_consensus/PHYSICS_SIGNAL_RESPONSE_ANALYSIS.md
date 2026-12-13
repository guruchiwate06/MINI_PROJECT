# Physics Signal Response Analysis (`Phase E2–E4`, Time, Frequency, and Spatial Wavelength)

## 1. Measurement Scope
Across all `20` prepared `2 kHz` waveform arrays, zero-DC time, Hann-windowed averaged PSD (`nperseg=256`, `hop=128`, restricted to `[5, 450] Hz` below the published `500 Hz` 4th-order Butterworth cutoff), and spatial-wavelength $\lambda = v/f$ descriptors were computed and compared on Fold 1 outer-train windows (`label==1` within `<=6 m` vs `label==0` background `>18 m`, strictly zero validation/test target inspection; `evidence/phase_e_physics_response_dev.csv`).

---

## 2. Time-Domain, Spectral-Band, and Wavelength Findings

| Physics Descriptor | Physical Domain | `train_pos` Median | `train_neg` Median | Pos/Neg Ratio | Fold 1 DEV Window AUC (Sign) |
|---|---|---:|---:|---:|---:|
| **`phys_b250_450_bogie`** | Spectral fraction `250–450 Hz` (bogies) | **0.02899** | **0.00843** | **3.4389x** | **0.7691 (+)** |
| **`phys_b100_250_bogie`** | Spectral fraction `100–250 Hz` (bogies) | **0.06418** | **0.04239** | **1.5140x** | **0.6467 (+)** |
| `phys_b30_100_bogie` | Spectral fraction `30–100 Hz` (bogies) | 0.18044 | 0.19660 | 0.9178x | 0.5626 (-) |
| `phys_b5_30_bogie` | Spectral fraction `5–30 Hz` (bogies) | 0.70582 | 0.72911 | 0.9681x | 0.5896 (-) |
| `phys_mad_no2` | Clean 5-channel MAD (excl. `Ch2`) | **0.16772** | **0.13747** | **1.2200x** | **0.6115 (+)** |
| `phys_ent_no2` | Normalized PSD entropy (`5–450 Hz`, excl. `Ch2`) | 0.39660 | 0.37587 | 1.0551x | 0.6349 (+) |
| `phys_centroid_hz_bogie` | PSD spectral centroid (Hz) | 73.512 Hz | 65.965 Hz | 1.1144x | 0.6026 (+) |
| `phys_centroid_wl_m_bogie` | Dominant wavelength $\lambda = v / f_{\text{cent}}$ | **0.1300 m** | **0.1621 m** | **0.8019x** | **0.6686 (-)** |
| `phys_impulse_bogie` | `p99(|a|) / MAD` (bogies) | 4.1095 | 6.6667 | 0.6164x | 0.7812 (-) |
| `phys_kurt_no2_max` | Max excess kurtosis (excl. `Ch2`) | 0.9855 | 3.1965 | 0.3083x | 0.7030 (-) |
| `phys_rise_decay_abs_bogie` | Half-window energy log-asymmetry | 0.4528 | 0.6980 | 0.6487x | 0.6480 (-) |

---

## 3. Core Physical Insights (Why Broadband HF & MAD Outperform Window Kurtosis)
1. **`250–450 Hz` Broadband Excitation (`3.44x`) Is the Cleanest Track Signature:**
   - Inside `±6 m` positive defect windows, high-frequency wheel-rail impact energy shifts dramatically upward from `0.00843` to `0.02899` (`+244%`, `AUC = 0.7691` from a single feature), shrinking dominant spectral wavelength from `16.2 cm` to **`13.0 cm`** (`AUC = 0.6686`).
2. **Why `phys_kurt_no2_max` & `phys_impulse_bogie` Have Negative Sign (`AUC 0.70–0.78 (-)`) at Window Level:**
   - Because each `0.5 s` window (`2.78–3.82 m` long) near a documented joint/switch captures **sustained broadband elevated vibration** (raising `MAD` `+22%`), individual micro-peaks sit on top of an already active floor -> **lower kurtosis (`0.99`) and lower peak-to-MAD (`4.11`)** than isolated clutter ticks over quiet tangent rail (`kurtosis = 3.20`, `impulse = 6.67`).
   - This directly explains why assuming `+kurtosis` helps blindly at candidate level degrades clutter separation, whereas **local `[15, 45] m` annulus contrast in `250–450 Hz` and `MAD` aligns cleanly with actual joint/switch mechanics**!
3. **Wavelength Resolution Bounds (`E4`):** At `20.0–27.5 km/h` (`5.56–7.64 m/s`) and `0.5 s` windows below `500 Hz`, resolvable track wavelengths span $\lambda_{\min} \approx v/450\text{ Hz} \approx 1.2\text{--}1.7\text{ cm}$ cleanly, while long wavelengths $\lambda > 1.4\text{ m}$ exceed Rayleigh half-window resolution and blend into `5–30 Hz` rigid-body motion (`AUC` inverse).
