# Temporal bottleneck repair

**Repaired but redundant at the primary workload.** The dominant measured bottleneck was the compact temporal encoder. Restoring the historical residual design moved eight-epoch development ROC AUC from 0.466 to 0.937 under the same unweighted BCE. Positive weighting moved the compact model to 0.617. Extending its weighted training to 32 epochs raised it to 0.784. The controlled encoder effect averages +0.385 AUC across losses, compared with +0.066 for weighting. The original compact score reproduced and the checked artifacts aligned.

The selected 36,313-parameter residual repair recovers useful standalone discrimination. Its held-out window AP/AUC is 0.280/0.711, up from 0.091/0.485. The frozen blend uses 25% of this TCN and 75% of the 18-feature RF, then applies local adjustment followed by 10 m smoothing. This raises original V2 from 36/81 greedy and 42/81 exact to 44/81 under both policies. It ties the strongest archived RF + TCN spatial pipeline. The matched RF-only control gives 47/81 under both policies.

## Configuration to carry forward

Use the 18-feature RF followed by local adjustment and 10 m smoothing as the strongest observed primary research candidate. Eighteen features come from IQR, median absolute deviation and normalized Welch spectral entropy across six channels. At the frozen three-referral workload the 18-feature RF gains 13 and loses 10 matched opportunities compared with the archived greedy reference. Dropping one site changes the margin to between −2 and +6. Its lead also reverses under alternative grid settings and tolerances.

Keep the fixed-workload IEEE paper as the main contribution. The repair establishes an architectural explanation for the original temporal weakness and documents the remaining complementarity problem. The benchmark provides a transparent exploratory 47-hit candidate for predeclared independent comparison. The nine repeatedly observed sites and earlier test exposure limit the strength of any architecture or operational superiority claim. Further neural design should depend on evidence of a temporal contribution on independently surveyed sites or under a separately justified workload.

## Reproduce and verify

Validation compared the stated model ladder under matching inputs, training controls and both referral selectors. The RTX 5070 completed nine fold–seed comparisons, 102 snapshot identities, 36 purged inner fits for fusion and one locked retrospective replay. The results below contain aggregate files and checkpoint digests. Raw windows and model files remain on the designated GPU machine.

```text
python research/track_ot_v2_repair/verify_repair_evidence.py research/track_ot_v2_repair/evidence
python research/track_ot_v2_repair/summarize_repair.py research/track_ot_v2_repair/evidence
python -m unittest discover -s model_training/rail_care -p test_v2_temporal_repair.py -v
```

[Development comparison](evidence/development/) · [OOF fusion evidence](evidence/fusion/) · [Retrospective comparison](evidence/heldout/)

## Detailed reports

- [Reproduction](TEMPORAL_BASELINE_REPRODUCTION.md) and [alignment](DATA_AND_LABEL_ALIGNMENT_AUDIT.md)
- [Historical implementation](HISTORICAL_VS_V2_TCN_DIFF.md) and [failure diagnosis](TRAINING_FAILURE_DIAGNOSIS.md)
- [Class weighting](CLASS_WEIGHTING_EXPERIMENT.md), [encoder](RESIDUAL_ENCODER_EXPERIMENT.md), [factorial](FACTORIAL_ABLATION_RESULTS.md) and [convergence](TRAINING_CONVERGENCE_ANALYSIS.md)
- [Complementarity](TEMPORAL_COMPLEMENTARITY.md), [fusion](FUSION_REPAIR_RESULTS.md) and [physics sensitivity](PHYSICS_FEATURE_SENSITIVITY.md)
- [Operational results](OPERATIONAL_RECOVERY_COMPARISON.md), [paired site analysis](SITE_LEVEL_GAIN_LOSS_ANALYSIS.md) and [test exposure](TEST_EXPOSURE_AND_SELECTION_LOG.md)
