# Constrained Inspection Referral Selection Formulation (`Phase H`)

## 1. Operational Decision Problem
Given a single traversal $r$ with continuous utility map $u_r(x)$ sampled over a discrete grid or continuous peak scaffold $\mathcal{C}_r \subset \bigcup_{c=1}^{C_r} [a_{r,c}, b_{r,c}]$ (strictly union of disjoint observed common-support components for traversal $r$), select an ordered subset of inspection referrals $S_r \subset \mathcal{C}_r$ optimizing track maintenance utility under hard operational constraints:

$$\max_{S_r \subset \mathcal{C}_r} \sum_{x \in S_r} u_r(x) \quad \text{subject to} \quad |S_r| \le K, \qquad |x - x'| > d_{\min} \;\;\forall\, x \neq x' \in S_r,$$

with primary field-workload parameters:
- **Pass regime:** Single traversal ($1$-pass operational endpoint; secondary `2`-pass and `3`-pass intersections evaluated separately without pooling denominators).
- **Referral budget:** $K = 3$ (secondary stress tests $K \in \{1, 5\}$).
- **Minimum physical spacing:** $d_{\min} = 20.0\text{ m}$ strictly (`|x - x'| > 20.0 m`).
- **Localization matching tolerance (evaluation only; never visible to selector):** $\tau = 5.0\text{ m}$ inclusive ($|x - x_{\text{site}}| \le 5.0\text{ m}$) under **one-to-one matching** (`EventScorer`), secondary checks $\tau \in \{10.0, 15.0\}\text{ m}$.

---

## 2. Candidate Representation: Full Grid vs Peak Scaffold vs Sub-Grid Centroid
Phase A (`PCMC_REFERENCE_REPRODUCTION.md`) proves why candidate set choice $\mathcal{C}_r$ directly governs constrained optimization quality:

1. **Full `0.5 m` Grid (`evaluate_referrals`):** Exact additive Dynamic Programming (`exact_additive` / weighted interval scheduling) can place two referrals immediately outside the `>20.0 m` exclusion radius on opposing flat shoulders of a broad high plateau (`x_peak - 10.5 m`, `x_peak + 10.5 m`), sacrificing true peak localization (`50/81` -> `48/81` exact on test, `2.7046 m` MAE).
2. **Local-Maximum Peak Pool (`extract_continuous_peaks`, `local_max`):** Restricts $\mathcal{C}_r$ to genuine spatial extrema (flat plateaus represented by their midpoint index), eliminating shoulder-splitting cleanly (`50/81 greedy == 50/81 exact`, test MAE `2.5754 m`).
3. **Sub-Grid Score-Squared Centroid (`refine_centroid_m = 2.5 m`):** Shifts each peak $x_k$ strictly inside its support component $[a_{r,c}+0.05, b_{r,c}-0.05]$ via
   $$x_k^{\text{ref}} = \frac{\sum_{|x - x_k| \le 2.5} x \, \max(0, u_r(x) - u_{\min})^2}{\sum_{|x - x_k| \le 2.5} \max(0, u_r(x) - u_{\min})^2},$$
   further reducing `CPRR-1_c25` test MAE to `2.4511–2.4606 m` without touching target labels.
4. **Support Scaffold Attachment (`build_support_scaffold`):** Because `EventScorer` computes `covered_site_traversals` from the `[support_min_m, support_max_m]` union of scored rows, passing peak points alone can undercount opportunities near boundaries unless zero-probability scaffold spans $[a_{r,c}, b_{r,c}]$ are attached. All PCMC peak evaluations attach full observed scaffolds so every method is graded on identical denominators (`27` val, `585` OOF, `81` primary test).

---

## 3. Greedy vs Exact Dynamic Programming & Spacing Regimes
- **Greedy Non-Maximum Suppression (NMS):** Picks $\arg\max_{x \in \mathcal{C}_r} u_r(x)$ iteratively while removing $[x - d_{\min}, x + d_{\min}]$. Complexity $O(|\mathcal{C}_r| \log |\mathcal{C}_r| + K|\mathcal{C}_r|)$, strictly order-consistent (rank 1..K prefix stability).
- **Exact Constrained Additive Optimum (`exact_additive`):** Exact $O(K |\mathcal{C}_r|)$ DP maximizing $\sum_{j=1}^K u_r(x_j)$ over sorted unique strictly increasing coordinates $x_1 < \dots < x_{|\mathcal{C}_r|}$. Duplicate centroid-clipped coordinates within `1e-6 m` are deterministically deduplicated (retaining highest score) prior to DP.
- **Multi-Pass Common-Support Consensus:** For pass groups $G$ of size $P \in \{2, 3\}$, individual run continuous maps $u_r(x)$ are aligned on `0.5 m` track grid points inside the intersection $\bigcap_{r \in G} \text{Support}(r)$ and combined via arithmetic mean before candidate extraction and selection.
