# L01. Synthetic validation

The experiment ran on the RTX 5070 laptop for two abstract rail-coordinate layouts, 60 seeds each and three held-out displacement regimes. Each layout contains three sites and a fixed feasible set of referral candidates. Inputs contain common route registration offsets, individual location perturbations and noisy additive evidence. Clustered and spread layouts give distinct spacing constraints.

Worst-shift and expected coverage use identical modeled target worlds. Additive and uniform arms receive less explicit information. Tight clustering, underfill, covariance between locations and severe out-of-model displacement can each affect the outcome. This simulator varies spacing and offsets. The fixed budget, fixed target count and absence of physical sensor or vehicle dynamics limit the interpretation. In the spread ±24 m case, uniform averaged 0.128 hits, worst-shift coverage 0.046 and exact additive 0.000. Reporting this case preserves the observed failure despite gains in other regimes.

[Full seeded output](../../model_training/rail_care/evidence/phase2_uncertainty/by_layout.csv) · [Exact aims and limitations](ROBUST_SPATIAL_OPTIMIZATION_REPORT.md)
