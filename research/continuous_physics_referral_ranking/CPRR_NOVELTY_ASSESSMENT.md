# Literature Comparison & Novelty Assessment (Phase O)

## 1. Verified Literature Alignment Matrix

Comparing CPRR's components against verified prior publications anchored in [LITERATURE_TO_BOTTLENECK_MATRIX.md](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_cprr/research/rail_vivid_deep_diagnosis/LITERATURE_TO_BOTTLENECK_MATRIX.md) and [VERIFIED_LITERATURE_MATRIX.csv](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_cprr/research/VERIFIED_LITERATURE_MATRIX.csv):

| CPRR Component | Established Prior Art (Verified References) | Assumption Alignment with Rail-VIVID | Relation & Novelty Distinction |
| --- | --- | --- | --- |
| **Candidate-Level Pairwise & Listwise Learning to Rank (`Phase D`)** | Standard Pairwise Logistic LTR (Burges et al. RankNet family) & Listwise Softmax LTR / Decision-Focused Top-K Learning (**DFL** survey: Mandi et al., JAIR 2024; **SOFT** Differentiable Top-K: Xie et al., NeurIPS 2020) | **Partial hold:** Standard tabular LTR optimizes within-traversal relative ranking rather than per-window binary BCE; limited by only `4–5` distinct physical sites per training split (`cand_label` scarcity). | **Zero mathematical novelty claimed.** CPRR applies established pairwise/listwise objectives rather than proposing a new ranking loss. |
| **Continuous Multiscale Peak Extraction (`Phase C & E`)** | 1D spectral peak interpolation & Soft-NMS (Bodla et al., ICCV 2017; scipy prominence / scale-space) | **Direct hold:** Eliminates `5 m` lattice aliasing (`14/81` swing); however, physical `±4.8–6.7 m` run scatter limits gains from very narrow (`r <= 3 m`) smoothing. | **Empirical & Domain Application.** Demonstrates candidate-morphology adaptation (`narrow_to_broad`) under real GNSS scatter. |
| **Weakly Supervised / Incomplete Negative Handling (`Phase C3`)** | **ABMIL** (Ilse et al., ICML 2018); **nnPU** Non-Negative Positive-Unlabeled Risk (Kiryo et al., NeurIPS 2017); FRA Inspection Effectiveness (FRA 2020) | **Partial hold:** Explicitly avoids punishing `(5, 18] m` spillover candidates as clean negatives and treats `> 18 m` spikes as unlabeled clutter. | Applies standard buffer exclusion & relative preference cleanly rather than inventing new PU risk estimators. |
| **Speed/Nuisance Physics Contrast (`Phase F`)** | Speed-invariant spectral entropy (Wei et al., Sensors 2017); Rail drive-by UDA (Ghiasi & Malekjafarian, 2025) | **Direct hold:** `[15, 45] m` annulus MAD/RMS/entropy contrast cancels baseline vehicle mount/speed scale differences locally without tachometers. | Integrates physics contrast directly with continuous peak morphology in one candidate vector. |
| **Constrained `K=3` `>20 m` Selection (`Phase H`)** | Weighted Interval Scheduling DP (Kleinberg & Tardos); Maximal Coverage / NMS (Church & ReVelle, 1974) | **Direct hold:** Peak-filtered DP (`exact_additive`) prevents shoulder-splitting across flat smoothed plateaus (`17 -> 27/27`). | **Standard algorithmic optimization.** Evaluated solely as operational wrapper. |

---

## 2. Explicit Novelty Verdict

1. **Methodological Novelty:** **None claimed** over standard pairwise/listwise LTR, weighted interval scheduling, or multi-scale peak morphology.
2. **Diagnostic & System/Operational Contribution:** Genuine scientific value lies in **re-framing railway onboard defect screening from fixed-grid window classification (window AUC) to continuous physics-aware candidate ranking**, plus empirically proving **where candidate LTR succeeds vs. where `n <= 9` physical sites limits further learned ranking complexity**!
