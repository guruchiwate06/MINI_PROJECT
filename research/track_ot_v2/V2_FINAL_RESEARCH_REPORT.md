# TRACK-OT++ V2 research report

The frozen vibration-first V2 challenger recovered **36/81 with greedy selection and 42/81 with exact selection**. The historical local RF + TCN recovered 42/81 under either policy. The highest observed result, **44/81 under both selectors**, came from applying local contrast and then moving-average smoothing to the archived RF + TCN scores. The paired difference was 16 new hits and 14 losses. It changed sign when the most favorable site was removed.

The controlled local ranking objective did not improve the matched BCE controls. A small TCN could be trained with low resource use, but its addition did not improve the best physics-and-spatial pipeline. The frozen model reached 50/81 for the secondary two-traversal exact operating point, versus 45/81 for the historical local blend. It reached 42/81 at the primary one-traversal point with the same selector.

## IEEE manuscript decision

Keep the fixed-workload paper as the main contribution. V2 provides an ablation showing that spatial processing can change recovery under a fixed workload and that a plausible localization loss can worsen it. The 44/81 result belongs in a sensitivity analysis alongside site-level trade-offs. The evidence is from nine repeated sites on a corridor with historical test exposure, and the method has no independent model-superiority result. The separate Phase V and IEEE architecture branches preserve manuscript history.

The supplementary 18-feature RF reached 20/27 greedy and 22/27 exact on outer validation. The pinned 66-feature RF reached 12/27 under either selector. This identifies a compact physics candidate for a future registered replication. A new site inventory should establish a common route, independent target locations and uncertainty bounds before comparing it with the two-stage archived-score treatment.

## Evidence and outputs

- [Original failure diagnosis](TRACK_OT_V1_FAILURE_DIAGNOSIS.md) and [successful components](SUCCESSFUL_COMPONENT_INVENTORY.md)
- [Architecture diagram](V2_ARCHITECTURE_SPECIFICATION.md) and [mathematical formulation](V2_MATHEMATICAL_FORMULATION.md)
- [Evaluation protocol](V2_EXPERIMENT_PROTOCOL.md), [test exposure](V2_TEST_EXPOSURE_REGISTER.md) and [experiment registry](V2_EXPERIMENT_REGISTRY.csv)
- [Baseline comparison](V2_BASELINE_COMPARISON.md), [ablations](V2_ABLATION_RESULTS.md), [complementarity](ERROR_COMPLEMENTARITY_ANALYSIS.md) and [robustness](V2_ROBUSTNESS_ANALYSIS.md)
- [Novelty assessment](V2_NOVELTY_ASSESSMENT.md)

The RTX 5070 restored 20/20 Rail-VIVID acceleration arrays with matching historical checksums and passed a CUDA forward/backward smoke test. It completed nine development fold–seed pairs, 81 temporal checkpoints and one locked 51-arm held-out replay. The held-out pass took approximately 4 min 55 s. The aggregate replay and freeze can be verified by running `python research/track_ot_v2/check_evidence.py research/track_ot_v2/evidence`. The protocol covers run- and site-disjoint folds within Rail-VIVID, with separate nested OOF fits for the stack. Further confirmation requires a new qualifying surveyed corridor or physical sites. Camera experiments remain gated by reviewer annotations and marker-independent correspondence.

[RTX evidence commit](https://github.com/guruchiwate06/MINI_PROJECT/commit/3ac5a5ce9bd1b0a3897d6de74d3db74d4e68af4a) · [Supplementary physics evidence](evidence/physics_development/physics_development.json) · [Synthetic CI run](https://github.com/guruchiwate06/MINI_PROJECT/actions/runs/48592437193)
