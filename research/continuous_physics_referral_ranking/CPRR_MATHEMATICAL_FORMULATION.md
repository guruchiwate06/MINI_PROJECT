# CPRR Mathematical Formulation (Phase H)

## 1. Continuous Map & Candidate Extraction

Given window scores $p_w \in [0, 1]$ at GNSS midpoint chainages $x_w$ for traversal $r$, local background contrast adjustment yields window contrast scores:
$$
\tilde{p}_w = \tfrac{1}{2} p_w + \tfrac{1}{2} \operatorname{clip}_{[0,1]}\!\left(\frac{\operatorname{logit}(p_w) - \operatorname{med}_{B(w)}(\operatorname{logit}(p))}{6 \max(0.5,\, 1.4826\,\operatorname{MAD}_{B(w)}(\operatorname{logit}(p)))}\right)
$$
over annulus $B(w) = \{u : 10 \le |x_u - x_w| \le 40\text{ m},\, \kappa(u) = \kappa(w)\}$ where $\kappa(\cdot)$ denotes the contiguous observed support component. Evaluating unquantized onto a $0.5\text{ m}$ lattice inside common observed support yields the continuous spatial score curve at scale $R$:
$$
S_R(x) = \frac{\sum_{w : |x - x_w| \le R} K_R(x - x_w)\,\tilde{p}_w}{\sum_{w : |x - x_w| \le R} K_R(x - x_w)}, \quad K_R(d) = \mathbf{1}_{|d| \le R}.
$$
The label-blind candidate pool $C(r) = \{x_1, \dots, x_{M_r}\}$ consists of continuous local maxima (or plateau midpoints) of $S_{10}(x)$ (or multiscale union $C_{10}(r) \cup C_{5,\ge 3\text{m}}(r)$), strictly within valid support components without bridging unsupported track gaps.

---

## 2. Candidate Representation & Learned Ranking Utility

Each candidate $c_i \in C(r)$ is mapped via a label-blind extractor to a bounded feature vector $\phi(c_i) \in \mathbb{R}^d$ ($d \in \{37, 38, 40, 41, 45\}$) spanning five orthogonal families (detector evidence, multi-scale peak morphology, self-calibrated physics contrast, neighborhood competition, and support/speed reliability).

We distinguish three utility formulations trained strictly inside double-disjoint development splits:
1. **Pairwise Logistic Preference (`PairwiseLogisticRanker`):** Minimizes regularized within-traversal preference loss on training pairs $(i, j) \in C^+(r) \times C^-(r)$ ($y_i = 1 \le 5\text{ m}$, $y_j = 0 > 18\text{ m}$, ignoring $(5, 18]\text{ m}$ ambiguity buffer):
$$
\min_w \frac{\lambda}{2} \|w\|_2^2 + \sum_{r} \sum_{(i,j) \in \mathcal{P}(r)} \alpha_{ij} \log\!\Big(1 + \exp\big(-w^\top (z(\phi(c_i)) - z(\phi(c_j)))\big)\Big),
$$
with site-balanced weights $\alpha_{ij}$ and higher emphasis on top-ranked hard background distractors.
2. **Listwise Top-K Alignment (`ListwiseLinearRanker`):** Minimizes within-traversal softmax cross-entropy over non-ambiguous candidates:
$$
\min_w \frac{\lambda}{2} \|w\|_2^2 - \sum_{r} \sum_{i \in C_{\text{elig}}(r)} \frac{y_i}{\sum_k y_k} \log \frac{\exp(w^\top z(\phi(c_i)))}{\sum_{j \in C_{\text{elig}}(r)} \exp(w^\top z(\phi(c_j)))}.
$$
3. **Conservative Residual Utility Blend (`res_{\alpha}`):** Combines calibrated base score with learned candidate ranking probability:
$$
u(c_i) = (1 - \alpha)\, S_{10}(x_i) + \alpha\, \hat{r}_\theta(\phi(c_i)), \quad \alpha \in [0, 1].
$$

---

## 3. Constrained Physical Referral Selection vs. Ground-Truth Matching

### Operational Decision Optimization (Target-Free)
Given candidate coordinates $x_1 < x_2 < \dots < x_M$ and learned utilities $u(c_i) \ge 0$, selection chooses subset $S \subseteq \{1, \dots, M\}$ under budget $K = 3$ and hard exclusion radius $\Delta_{\min} = 20.0\text{ m}$:
$$
\max_{S \subseteq \{1,\dots,M\}} \sum_{i \in S} u(c_i) \quad \text{s.t.} \quad |S| \le K,\qquad |x_i - x_j| > 20.0\text{ m}\;\; \forall\, i \ne j \in S.
$$
- **Greedy Non-Maximum Suppression:** Iteratively selects $\arg\max_{i \notin \text{excluded}} u(c_i)$ and removes all candidates within $|x - x_i| \le 20.0\text{ m}$.
- **Exact Dynamic Program (`exact_additive`):** Solves the maximum-weight $K$-cardinality independent set of a $20\text{ m}$-interval conflict graph in $O(M K)$ time via standard weighted interval scheduling (Kleinberg & Tardos). Note: No mathematical novelty is claimed for standard logistic LTR or DP interval scheduling.

### Evaluation Ground-Truth Matching (`EventScorer`)
Strictly disjoint from optimization: chosen referrals $\{x_{i_1}, \dots, x_{i_K}\}$ are matched one-to-one against documented targets within `tolerance_m = 5.0 m` inclusive (`error_m <= 5.0 m`) over common observed route intervals.
