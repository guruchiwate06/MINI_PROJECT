# Mathematical writing and equation notes

## Design definitions

| Symbol | Meaning |
| --- | --- |
| c, t, w | Directional corridor, traversal and scoring window respectively |
| s(w,t) | Frozen detector score on a window; binary proxy AP uses the declared window label convention |
| S | Common eligible observation support for a fixed comparison. Intersection uses all three archived held-out passes in each fold, even in a one-pass list |
| xᵢ, Δ, o | Eligible ordered chainage center in metres, grid width and boundary origin. The code uses xᵢ = o + (i+½)Δ |
| qᵢ | Score aggregated at xᵢ over selected pass subset and transformed by the stated score rule |
| T | Distinct documented target IDs located within eligible support |
| K, d, τ | Referral budget, minimum separation exclusion and localization tolerance |
| zᵢ, mᵢⱼ | Binary referral and match indicators |
| R, H | Selected chainage set and count of matched sites |

The bounded code computes a set of fully covered segments per archived pass based on support extents and presence of a segment score, then intersects the sets. It attaches label and site ID columns after support selection. Those columns act as integer metadata checks in score aggregation and support evaluation. They do not enter the selection sort, weighting or spacing. The historical geography and labeled fitting remain part of the retrospective design. A future single-pass study should declare a measured/support mask before opening targets and avoid borrowing availability from later traversals. [Segment builder](../../../model_training/followup/bounded_source/railvivid/repeated.py) · [Score and referral code](../../../model_training/followup/bounded_source/railvivid/spatial_consensus.py)

## Stage 1 — Score and geometry

- Feasible candidates xᵢ∈S, zᵢ∈{0,1}, Σᵢzᵢ≤K.
- For each i≠j with |xᵢ−xⱼ|≤d, enforce zᵢ+zⱼ≤1. Feasible accepted pairs have distance **strictly greater** than d.
- Primary greedy: descending qᵢ, increasing chainage for ties, reject if any earlier accepted referral is at or within d.
- Exact additive: lexicographically maximize (Σzᵢ, Σqᵢzᵢ). Within an objective tie, choose earlier sorted indices. Return attainable cardinality even with negative scores. Compact recurrence for weights **F(i,k) = max(F(i−1,k), F(p(i),k−1)+qᵢ)**, where p(i) is the number of earlier candidates strictly below xᵢ−d. Set F(i,0)=0 and infeasible F(0,k>0)=−∞. Evaluate greatest feasible k≤K.
- Separate a general O(nK) DP state count from the actual tuple-copy implementation. With predecessor binary search and stored tie tuples, worst-case O(n log n + nK²) time and O(nK) working storage. Exactness is for machine-represented inputs.

## Stage 2 — Matching after selection

- Create E={(i,j)∈R×T: |xᵢ−tⱼ|≤τ} with **inclusive** τ. Enforce at most one edge per referral and target.
- Lexicographically maximize (Σmᵢⱼ, −Σ|xᵢ−tⱼ|mᵢⱼ), with mᵢⱼ∈{0,1} only on E.
- Historical EventScorer uses linear assignment with a penalty large enough to prefer an additional eligible match before minimizing total error. Because selected referrals are >20 m apart and scorer merge gap is 5 m, fixed-list candidates remain distinct. Phase V independently checks ordered DP cardinality/minimum error on chainage and ties by exhaustive assignment.
- H=Σmᵢⱼ. Recovery H/|T|, efficiency H/|R| and mean matched localization error Σ|xᵢ−tⱼ|mᵢⱼ/H. Report the ratio as undefined with a zero denominator. The generic historical helper returns 0.0 for empty event precision. Do not imply the helper changed; the reported primary lists are full and no zero-case discrepancy changes the findings.
- Known target absence in an incomplete inventory leaves unknown field status. Keep unmatched referrals separate from validated false positives or false-alarm rates. Coverage or route effort is a separate quantity, not a fixed proxy for crew labour.

## Author-ready technical notes

The original synthetic case uses five windows at 0, 1, 50, 75, 100 m. The positive windows at 0 and 1 both belong to target A, and 100 is target B. With K=2 and d=20 m, score order (0, 1, 50, 100, 75) gives AP=(1+1+3/4)/3≈0.917 and greedy referrals (0, 50), one matched target under τ=5 m. Order (0, 100, 50, 75, 1) gives AP=(1+1+3/5)/3≈0.867 and greedy referrals (0, 100), two matches. Label the example as constructed. The measured 25-arm comparison carries the main argument.

[Historic assignment code](../../../model_training/followup/bounded_source/railvivid/events.py) · [Exact selector and independent DP](../../../model_training/rail_care/referral_selection.py) · [Phase V derivation and tests](../../../research/submission/ALGORITHM_SPECIFICATION.md)
