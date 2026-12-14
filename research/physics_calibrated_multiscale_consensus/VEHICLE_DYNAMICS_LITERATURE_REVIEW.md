# Vehicle Dynamics & Drive-By Track Monitoring Literature Review (Phase E1)

## 1. Scope & Verified Evidence Rules
This review establishes the physical, mechanical, and signal-processing foundations connecting onboard Class 230 vibration observations to localized rail defects, using verified instrumentation specs from **Rail-VIVID** (Ma, Flanigan, Bergés, & Brooks, *Nature Scientific Data*, DOI `10.1038/s41597-026-07555-y`) alongside established drive-by railway SHM literature and verified project literature records (`VERIFIED_LITERATURE_MATRIX.csv` / `LITERATURE_TO_BOTTLENECK_MATRIX.md`).

---

## 2. Multibody Transfer Path: Rail Defect to Axle-Box, Bogie, and Carbody
In conventional passenger/shuttle rail vehicles (including the Class 230 D78 conversion in Rail-VIVID), accelerometers sit across three distinct mechanical isolation stages:

1. **Axle-Box Accelerometers (`Ch2` Front Axle, `Ch4` Back Axle — unsprung mass):**
   - Established literature (Molodova et al.; Weston et al.; *ScienceDirect* ABA reviews) demonstrates that axle-box housings sit directly on wheelset bearings and experience unfiltered wheel-rail impact impulses, shortwave rail corrugations (`< 0.3 m` wavelength), dipped joints, and insulated joint shocks.
   - **Trade-off / Failure Mode:** Because unsprung masses sit close to prime-mover/traction auxiliaries and un-isolated tread roughness, ABA channels carry substantial non-track vibration. In Rail-VIVID specifically, Table 1 (`10.1038/s41597-026-07555-y`) explicitly documents **engine/drivetrain mechanical noise on `Ch2` (Front Axle)** relative to `Ch4` (Back Axle).

2. **Bogie Frame Accelerometers (`Ch1` Front Bogie, `Ch3` Back Bogie — primary-suspended mass):**
   - Primary suspension (chevrons/springs) attenuates the highest wheel-tread chatter (`> 500 Hz`, further bounded by Rail-VIVID's 8th-order Bessel analog filter + 4th-order 500 Hz Butterworth low-pass post-filter) while transmitting impulsive bogie-frame bounce, pitch, and mid-band (`30–450 Hz`) impact energy from rail joints and switch frogs.
   - Because each bogie spans ~2–3 m and traverses a point defect at a predictable bogie-to-bogie longitudinal delay $\Delta t_{\text{bogie}} \approx L_{\text{bogie}} / v$, simultaneous or causally lagged bilateral bogie excitation distinguishes localized track singularities from isolated sensor faults.

3. **Carbody Accelerometers (`Ch5` Front Body, `Ch6` Middle Body — secondary-suspended sprung mass):**
   - Double isolation (primary + secondary suspension) heavily low-passes transient impacts into smooth low-frequency (`1–30 Hz`) heave/pitch/roll ride-quality responses.
   - Consequently, a **genuine point rail joint or switch discontinuity** exhibits a strong **bogie/clean-axle to carbody RMS & high-frequency amplification ratio** ($\text{RMS}_{\text{bogie}} / \text{RMS}_{\text{body}}$ and $100\text{--}450\text{ Hz}$ energy excess), whereas low-frequency track-geometry/body suspension bounce or engine idle noise produces inverted or single-channel ratios.

---

## 3. Speed Scaling, Wavelength Mapping, and Direction Effects
Drive-by railway SHM physics implies three fundamental speed-dependent effects:
1. **Amplitude & Impulse Energy Scaling:** Wheel-rail dynamic impact force $F_{\text{imp}}(v)$ over a dipped rail joint or gap grows monotonically with speed $v$, raising background noise RMS, median absolute deviation (MAD), and broadband high-frequency PSD across `20 -> 27.5 km/h` runs even over defect-free tangent rail.
2. **Spatial Wavelength vs Excitation Frequency ($\lambda = v / f$):** A fixed physical defect length $\lambda$ produces temporal frequency $f = v / \lambda$. Across Rail-VIVID's narrow operational speed range (`20.0–27.5 km/h` = `5.56–7.64 m/s`), a `1.375x` speed increase shifts fixed physical wavelengths linearly upward in frequency (`f(27.5) = 1.375 * f(20.0)`), while at constant `0.5 s` temporal windows (`1000` samples @ `2 kHz`), spatial window length expands from **`2.78 m`** (`20 km/h`) to **`3.82 m`** (`27.5 km/h`) and window stride expands from `1.39 m` to `1.91 m`.
3. **Resonance & Cross-Line Generalization Risk:** Ghiasi & Malekjafarian (2025) and Wei et al. (*Sensors* 2017) highlight that fixed spectral band classifiers and amplitude-sensitive features break across speed changes and different vehicles/lines unless normalized via **local spatial contrast / within-run background annulus (`[15, 45] m`)** or **speed-detrended residuals + normalized spectral entropy**.

---

## 4. Candidate Localization, Scale-Space Correspondence, and Weak Labels
Three non-neural pillars explain why window AUC improvements (`0.849 -> 0.860`) need not improve physical inspection hits under `K=3` `>20 m` budget constraints:
1. **Peak Persistence vs Smoothing Suppression:** Fixed broad smoothing (`box10`, `±10 m` = `20 m` support) reduces GNSS coordinate jitter (`±0.8 m` repeatability plus un-PPS software-polled lag) and merges double-bogie/double-wheel hits into single broad humps, but **suppresses sharp narrow track discontinuities** when neighboring clutter elevates the `10 m` average. Scale-space persistence tracking (keeping `box5`/`box3` peaks that correspond consistently across scales) preserves narrow impulses without promoting single-window noise spikes (analogous to Soft-NMS / scale-space maxima tracking; Bodla et al., *ICCV* 2017).
2. **Weak Label Alignment:** Generating binary labels by thresholding GNSS-derived distance to physical site coordinates (`r_pos = 6 m`, `r_buf = 18 m`) optimizes binary separation between `[0, 6] m` and `>18 m` windows rather than **peak rank superiority** or **center-alignment accuracy (`<= 5 m`)** against competing off-site track clutter.
3. **Fixed Inspection Budget (`K=3`, `>20 m`):** Maximal coverage / Weighted Interval Scheduling (Church & ReVelle, 1974; Kleinberg & Tardos) places strict competition between high-scoring true sites and high-amplitude track clutter across `1.4 km`: eliminating noisy false candidates, nuisance engine responses (`Ch2`), and unstable RF split variance directly protects limited inspection slots.

---

## 5. Summary of Verified Design Implications for PCMC
| Mechanism from Literature | Verified Check in PCMC |
|---|---|
| Asynchronous GNSS / buffer timestamps | **Phase B:** Measure raw CSV GPS step hold, 6-channel cross-correlation lags vs `v`, and DEV-only shift tests |
| Random feature split sensitivity on correlated tabular stats | **Phase C:** Diagnose `ROBUST18` column permutation variance under `max_features="sqrt"` and stabilize via ensembles |
| Narrow-event suppression vs noise jitter under fixed `box10` | **Phase D:** Multi-scale continuous peak correspondence across `{0, 3, 5, 10, 15} m` + 3-tier oracle headroom |
| Axle/bogie/body attenuation + speed/Ch2 nuisance | **Phases E–F:** Quantify `Ch1/Ch3` bogie vs `Ch4/Ch2` axle vs `Ch5/Ch6` body energy/band/wavelength ratios + transparent utility |
