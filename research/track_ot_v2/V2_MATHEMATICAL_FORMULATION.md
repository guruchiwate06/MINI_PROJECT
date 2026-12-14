# Mathematical formulation

Let a held-out pass have fully observed grid centers `x_j`, window probabilities `p_i` and mean segment scores `q_j`. Scores can undergo supported smoothing or local adjustment. The local method clips a logit residual against the median of observed neighbors 10–40 m away after division by a floored MAD scale. It mixes the scaled residual with the original score. Grid and spatial controls are shared with the archive.

For a budget \(K\) and exclusion \(\delta=20\,\mathrm{m}\), the exact selector solves

$$
\max_{A\subseteq J}\sum_{j\in A}q_j,\qquad
|A|=\min(K,k_{\max}),\qquad |x_j-x_l|>\delta\quad(j\ne l).
$$

Here \(k_{\max}\) is the highest feasible cardinality. The dynamic program finds the last compatible predecessor for each ordered cell. Greedy chooses by decreasing score with increasing chainage as its tie-break. The evaluator finds maximum-cardinality one-to-one matching to documented sites at inclusive tolerance \(\tau\), minimizing aggregate localization distance among maximum-cardinality matchings.

For each training-site and traversal pair, sample one eligible positive window \(a\) within 5 m of the training site and one nonpositive window \(b\) in the 5–20 m annulus on that traversal. Exclude windows positively assigned to a site from competitor sampling. Annulus windows establish relative localization geometry and can have uncertain binary labels. With train-only logits \(z\), the local ranking term uses

$$
L_{\mathrm{rank}}=\operatorname{softplus}(0.5+z_b-z_a).
$$

The combined loss adds 0.25 times the sampled ranking term to weighted binary cross-entropy. Positive weights give each site an equal aggregate contribution and preserve the total positive weight. Binary classification excludes uncertain labels. Compare ordinary BCE, site-balanced BCE, the same ranking objective with labeled background beyond 20 m, and the local annulus variant using the same temporal architecture. These are pairwise surrogate objectives. Fixed workload, multi-site assignment and cross-list exclusion are evaluated after scoring.

For out-of-fold fusion, let \(\hat p_R,\hat p_T\) be predictions for a held-out joint run and physical-sector block from fits excluding both groups. Fit an L2-regularized logistic head on eligible OOF observations. The confidence gate interpolates toward the TCN with weight \(0.25+0.5|\hat p_T-0.5|\). TCN distance from 0.5 supplies a confidence proxy.
