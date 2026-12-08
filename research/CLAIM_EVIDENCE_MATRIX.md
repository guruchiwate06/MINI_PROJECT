# Claim and evidence matrix

| Claim | Status | Evidence and scope |
| --- | --- | --- |
| Forty-five ablation cells completed | Archived | The [run ledger](../model_training/followup/ablation_multifold_evidence/ablation_status_and_compute.csv) covers three folds, three seeds and five variants. Consult the ledger for completion status. |
| RF and generic OT exceed the full model in mean window AP | Archived | RF 0.3957, generic OT 0.3815, full TRACK-OT++ 0.3250, no drift 0.3449, vibration 0.3198 and no cross-run 0.3131. Generic OT changes multiple elements. [Fusion window summary](../model_training/followup/rf_complementarity_evidence/summary.csv) · [Ablation means](../model_training/followup/ablation_multifold_evidence/completed_summary.csv) |
| Equal RF + full scores better than RF at a coarser workload | Archived | Three passes and 10 m gave 19/27 vs 14/27 matches and tied RF + no drift. One pass and 5 m gave 23/81 vs 28/81. The counts reuse nine physical sites. [Fixed-referral outcomes](../model_training/followup/fixed_referral_complementarity_evidence/compact_endpoints.csv) |
| Purged DR-Train evaluation weakens the result for RF | Archived | Section-and-time-blocked AP follows 0.3178 in the exploratory comparison and 0.2596 after purging. Targets represent maintenance regions on the archived subset. [Purged summary](../model_training/followup/dr_train_purged_v2/purged_vs_exploratory_summary.csv) |
| Spread-weighted fusion matches RF and improves on equal TRACK-OT++ fusion on clean scores | Pilot complete | 28/81 for the gate and RF, 23/81 for equal fusion and 36/81 for validation-selected RF + TCN at the primary setting. [Pilot results](RAIL_CARE_PILOT_RESULTS.md) |
| Adaptive acquisition reduces workload at stable recovery | Pending | Needs a sequential replay with route support frozen independently of future passes. |
| Marker masking reduces detection shortcuts | Blocked | Needs training-side mask annotation, a separate mask-quality set and consistent downstream comparisons. |
| Adaptive multimodal fusion generalizes | Blocked | Needs an untouched synchronized camera-vibration corridor with surveyed point targets. The [DR-Train record](https://zenodo.org/records/5816232) describes a vibration and maintenance evaluation. The [AIRCAT deposit](https://zenodo.org/records/17607068) documents onboard sensor streams and a GPS-tagged route. |
