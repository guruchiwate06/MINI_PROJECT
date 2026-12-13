# Multi-Channel Event Timing & Cross-Correlation Study (`Phase B3`)

## 1. Methodology & Safeguards
All `20` prepared `2 kHz` waveform arrays were filtered with zero-phase 4th-order Butterworth bandpass (`20–450 Hz`) and summarized via `10 ms`-smoothed Hilbert analytic envelopes over `±4.5 s` centered at:
1. **Training site traversals** (Fold 1 outer-train `sites_tr` only — zero validation/test target exposure), and
2. **Unlabeled high-RMS background transients** strictly `> 30 m` away from all 9 physical sites (`3` top separated events per run across all `20` runs).

Cross-correlation lags (`y` vs `x`; `corr >= 0.35` gate to avoid spurious noise peaks) were searched out to `±3500 ms` for bogie-to-bogie (`Ch1–Ch3`) and axle-to-axle (`Ch2–Ch4`) pairs and `±450 ms` for same-truck and bogie-to-body pairs (`evidence/phase_b_multichannel_timing_summary.csv`, `evidence/phase_b_wheelbase_speed_lags.csv`).

---

## 2. Empirical Findings by Physical Channel Pair

| Channel Pair | Mechanism Tested | High-Corr Events (`>=0.35`) | Median Lag (AtoB / BtoA) | Mean Corr (AtoB / BtoA) | Physical Interpretation |
|---|---|---:|---:|---:|---|
| **`Ch3_BBogie` -> `Ch4_BAxle`** | Co-located Back truck transfer | Train: `36 / 57`<br>Unlabeled: `23 / 35` | `0.0 ms` / `+1.0 ms`<br>`+1.5 ms` / `+1.0 ms` | `0.560 / 0.519`<br>`0.522 / 0.484` | Tight mechanical coupling on same back truck (`<= 0.01 m` implied lag); reliable clean event witness in both directions. |
| **`Ch1_FBogie` -> `Ch2_FAxle`** | Co-located Front truck vs engine-noisy Ch2 | Train: **`1 / 1`** (of 20+)<br>Unlabeled: **`1 / 0`** | `-19.5 ms` / `-10.0 ms`<br>`-6.5 ms` / `—` | `0.467 / 0.524`<br>`0.495 / —` | **`Ch2` passes `corr >= 0.35` on only ~2% of events** — strong quantitative proof that documented Front-Axle engine noise masks transient track envelope alignment on `Ch2`. |
| **`Ch2_FAxle` -> `Ch4_BAxle`** | Front vs Back axle | Train: `1 / 1`<br>Unlabeled: `1 / 0` | `0.0 / -8.0 ms`<br>`+2.5 / — ms` | `0.735 / 0.766`<br>`0.793 / —` | Near-zero coherent pairs again due to `Ch2` stationary mechanical contamination. |
| **`Ch5_FBody` -> `Ch6_MBody`** | Rigid carbody structural transmission | Train: `36 / 58`<br>Unlabeled: `24 / 35` | **`0.0 ms / 0.0 ms`**<br>**`0.0 ms / 0.0 ms`** | `0.698 / 0.654`<br>`0.695 / 0.687` | Primary + secondary suspension low-passes impacts into synchronous carbody bounce/pitch (`<= 0.003 m` lag). |
| **`Ch1_FBogie` -> `Ch5_FBody`** | Front primary/secondary suspension group delay | Train: `4 / 1`<br>Unlabeled: `2 / 0` | `+93.5 ms` / `+275.5 ms`<br>`+137.0 ms` / `—` | `0.468 / 0.370`<br>`0.367 / —` | Carbody envelope lags front bogie peak by ~90–275 ms due to suspension transfer delay (~0.6–1.7 m). |
| **`Ch1_FBogie` -> `Ch3_BBogie`** | Front bogie vs Back bogie along car | Train: `33 / 36`<br>Unlabeled: `13 / 20` | Train: `+0.5 ms` / `+107.0 ms`<br>Unlabeled: **`+1132.5 ms` / `-1116.0 ms`** | Train: `0.573 / 0.513`<br>Unlabeled: `0.415 / 0.403` | Crucial contrast: on unlabeled sharp transients, `Ch1->Ch3` exhibits **clean directional sign flip (`+1.13 s` AtoB -> `-1.12 s` BtoA, `~7.1–8.0 m` implied wheelbase/truck separation)**; across extended `train_site` zones, wide structural excitation + speed spread (`IQR 146–224 ms`) mixes zero-lag railbed coupling with truck transit. |

---

## 3. Speed-Strata Lag Stability & Implications for `Phase E–F`
- In `evidence/phase_b_wheelbase_speed_lags.csv`, pooled `Ch1_FBogie -> Ch3_BBogie` lags still carry substantial variance (`median_abs_lag_ms` `105–218 ms`, implied `0.85–1.36 m` across speeds `20..27.5 km/h`), proving that **inter-sensor lag correlation cannot serve as a precise sub-meter registration clock**, primarily because trackbed structural vibration excites both bogies simultaneously on extended switches/joints while sharp localized bumps create `±1.1 s` directional shuttle lags!
- Equally important for **`Phase E` & `Phase F`**:
  1. `Ch3` (Back Bogie), `Ch4` (Back Axle), and `Ch1` (Front Bogie) show strong transient coherence (`0.48–0.57`), whereas **`Ch2` (Front Axle) is severely decoupled (`< 5%` coherent events)** due to documented engine noise.
  2. Consequently, cross-channel physical coincidence features MUST prioritize **clean channels `{Ch1, Ch3, Ch4, Ch5/6}`** rather than treating `Ch2` identically to `Ch4`!
