# PCMC Literature Comparison & Novelty Assessment (`Phase O`)

## 1. Established Prior Art Matrix

| PCMC Element | Verified Prior Art & Foundations | Empirical Role in PCMC | Novelty Claim Status |
|---|---|---|---|
| **Multi-Permutation / Multi-Seed RF Stabilization (`PCMC-1`, `PCMC-2`)** | Breiman (2001) Random Forests; classic Monte Carlo bagging variance reduction | Eliminates scikit-learn `BestSplitter` column-ordering variance (`50 -> 45/81` swing, `0.0204` prob std), boosting DEV OOF (`278 -> 286/585`) & test (`50 -> 53–54/81`) with `9/9` positive LOSO | **Zero algorithmic novelty claimed.** Standard bagging variance stabilization applied to resolve empirical column-order fragility. |
| **Unlabeled Directional Score-Map Alignment (`B1`, `PCMC-3`)** | Classic spatial cross-correlation registration (zero labels) | Measures `AtoB` vs `BtoA` corridor map lag (`r=0.90–0.96`, `<=0.5 m` shift) cleanly without inventing undocumented hardware geometry; tightens `PCMC-1` test MAE **`2.3459 -> 2.1862 m`** and `-2.5 m` resilience (`33 -> 38/81`) | **Zero algorithmic novelty claimed.** Clean target-free directional calibration. |
| **Continuous Gap-Isolated Peaks + Centroid Refinement** | Soft-NMS / Scale-space maxima (Bodla et al., ICCV 2017); `CPRR-1_c25` | Prevents grid-origin aliasing & full-grid shoulder-splitting (`exact` `48 -> 50/81`) | Extends CPRR continuous peak scaffold (`box10` + `2.5 m` centroid). |
| **Class 230 Cross-Channel Nuisance & Spectral Separation (`Phases B, E, F`)** | Molodova et al., Weston et al. (ABA vs bogie/body dynamics); Ma et al. (*Sci. Data* 2026); Wei et al. (*Sensors* 2017); Ghiasi & Malekjafarian (2025) | Quantifies `250–450 Hz` bogie PSD (`3.44x`), `Ch2` engine noise floor (`0.355 g` constant across speeds vs `+53–73%` clean track channels, `<2%` envelope coherence), and clean coincidence | **Scientific & empirical domain contribution:** First quantitative separation of `Ch2` traction noise, bogie/body attenuation, and speed drift on Rail-VIVID. |
| **Masked 1D Conv SSL Probe (`Phase G`)** | Masked time-series autoencoding on outer-train waveforms | Controlled RTX 5070 negative result (`0.651` AUC; `-1` OOF hit when blended) | Demonstrates empirically why deep SSL fails to beat `ROBUST18` on `n <= 9` physical sites. |

---

## 2. Explicit Novelty Verdict
1. **No Fake Architectural Novelty:** We explicitly **do NOT** claim `PCMC` invents a novel deep neural layer or learning-to-rank theorem. Notice that our simplest, lowest-variance stabilization (`PCMC-2_perm5_base` -> `53/81`; `PCMC-1_ens9_base` & `PCMC-3_ens9_reg_b1` -> **`54/81`**, MAE `2.186 m`) **outperformed both learned neural SSL (`Phase G`) and candidate-level multi-scale/GBDT re-rankers (`CPRR-3f = 47/81`, `PCMC-5/7 = 48–50/81`)!**
2. **Genuine Scientific & Diagnostic Contribution:** The enduring contribution of this campaign is **methodological diagnosis + stabilization of an inspection pipeline under extreme physical-site scarcity (`9` sites)**:
   - Proving **50 -> 45/81 feature-order sensitivity** was Monte Carlo `sqrt`-split noise (`PCMC-2/1` eliminates it and lifts test to `53–54/81` with `+2..+6` across **all 9/9 LOSO sites**!),
   - Proving **3-tier oracle separation** (`582/585` pool availability vs `351/585` `K=3` feasible DEV ceiling vs `75–76/81` test ceiling),
   - Quantifying **`Ch2` speed-invariant engine floor (`0.355 g`, `<2%` coherent)** vs **`250–450 Hz` track defect amplification (`3.44x`)**, and
   - Demonstrating cleanly why **more model capacity (`SSL`, `TCN`, `GBDT`) overfits `n=4–5` training sites**.
