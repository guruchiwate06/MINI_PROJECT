# Multi-Scale Physical Peak Correspondence (`Phase D1`)

## 1. Gap-Isolated Scale Space
To test whether `box10` smoothing hides sharp, short-wavelength defects or mixes multi-bogie shoulders, continuous maps were evaluated across five scales $r \in \{0.0, 3.0, 5.0, 10.0, 15.0\}\text{ m}$ on an exact `0.5 m` track grid inside connected observed `5 m` support components (`support_components`), strictly preventing interpolation across unsupported corridor gaps (verified by `test_pcmc.py::test_multiscale_gap_isolation_and_oracle_tiers`).

Four label-blind peak extraction pools (`refine_centroid_m = 2.5 m`) were compared strictly on DEV (`train_inner_oof` `585` opps, `outer_val` `27` opps):
- `box10`: local maxima of $r=10\text{ m}$ map
- `box5`: local maxima of $r=5\text{ m}$ map
- `union_5_10`: `box10` peaks plus deduplicated `box5` peaks `>= 3.0 m` away
- `union_3_5_10`: cascaded deduplicated union across $\{10, 5, 3\}\text{ m}$

---

## 2. Empirical Correspondence Behavior (`evidence/phase_d_correspondence_stats_dev.csv`)

| Detector | Pool | OOF Pos Peaks Near Train Sites (`<=5 m`) | Mean Pos Persistence (`0..5` scales) | Mean Neg Persistence | Pos Drift Span across Scales (m) | Fraction of Pos Peaks Splitting into `>=2` `box5` Maxima |
|---|---|---:|---:|---:|---:|---:|
| `rf18_softambig` | `box10` | 1254 | 4.663 | 4.456 | 4.192 | **0.5526 (55.3%)** |
| `rf18_softambig` | `box5` | 1165 | 4.619 | 4.486 | 4.093 | **0.6936 (69.4%)** |
| `rf18_softambig` | `union_5_10` | 1556 | 4.536 | 4.334 | 4.131 | 0.5604 |
| `rf18_softambig` | `union_3_5_10` | 1674 | 4.477 | 4.278 | 4.096 | 0.5299 |
| `rf18_ens9` | `box10` | 1252 | 4.658 | 4.442 | 4.146 | **0.5264 (52.6%)** |
| `rf18_ens9` | `box5` | 1162 | 4.590 | 4.471 | 4.030 | **0.7031 (70.3%)** |
| `rf18_ens9` | `union_5_10` | 1562 | 4.508 | 4.322 | 4.055 | 0.5423 |
| `rf18_ens9` | `union_3_5_10` | 1670 | 4.453 | 4.266 | 4.014 | 0.5168 |

---

## 3. Physical Interpretation
1. **Peak Splitting (`52.6%–70.3%`):** More than half of genuine training site passes break into **two or more `box5` local maxima** within `±4.0 m`, shifting apparent peak position by **`~4.0–4.2 m`** across $\{0, 3, 5, 10, 15\}\text{ m}$. This matches physical multi-axle/bogie impacts plus `0.5 s` window-straddle variation.
2. **Modest Pos-vs-Neg Persistence Separation:** True site peaks persist across slightly more scales (`4.66` vs `4.44–4.46`), but off-site track clutter also shows structured multi-scale support (`~4.45` scales), proving clutter represents genuine localized track roughness/features rather than single-sample digital spikes.
3. **Ensemble Effect on Splitting:** Averaging 9 RF seeds (`rf18_ens9`) reduces `box10` split rate slightly (`55.3% -> 52.6%`) and tightens cross-scale spatial drift (`4.19 -> 4.15 m`).
4. **Candidate Score Subtlety:** Evaluating score at the centroid-shifted position (`s10(cx)`) rather than peak height (`probability = s10(raw_peak)`) caused small rank inversions (`279 -> 273/585` on `rf18_ens9` OOF); preserving peak-height scores cleanly avoids flattening asymmetric maxima.
