# Robustness and sensitivity

| Perturbation | Result on archived Rail-VIVID replay |
| --- | --- |
| Grid origin, ten same-support variants | Greedy local and moving average each lead at five origins |
| Budget at 5 m, zero origin | Moving average led greedy at 1, 2, 5 and 10 slots, local adjustment at 3 |
| Tolerance at three slots | At 10 m and 15 m, local and pure contrast led the published eight-arm greedy sweep |
| Spatial suppression at three slots | Local greedy recovers 39, 42 and 42 of 81 at strict exclusion distances 10, 20 and 30 m |
| Candidate spacing | With 10 m grid and 5 m tolerance, local greedy drops to 28/81 and exact to 29/81 |
| Exact/additive versus greedy | At the primary setting local remains at 42/81, moving average rises from 41 to 42, and full TRACK-OT++ rises from 10 to 14 |
| Paired per-list exact change across replay | 382 wins, 8,283 ties and 218 losses across 8,883 reused configurations per policy |
| Three passes, 10 m, three referrals | Local 22/27 versus equal RF + full TRACK-OT++ 19/27 |

Greedy keeps a score, spacing and feasible-support tradeoff. Exact lists at larger budgets may replace earlier choices, so recovery can decline with a larger budget for this policy, despite filling the list. Holding the list fixed and widening the tolerance cannot decrease maximum-cardinality recovery. Matched counts still depend on route support, uncertainty and candidate geometry. [Policy sensitivity table](generated/policy_sensitivity.csv) · [Archived controls](../OPTIMIZATION_RESULTS.md)

Across 25 related archived arms, window AP and one-pass 5 m recovery have Spearman ρ=0.694. The AP leader, a 50/50 RF + no-drift blend, is recovery rank 10, achieving 0.926 per list versus 1.333 for the leading validation-selected RF + TCN in this 25-arm archive. Segment AP has a stronger association at 0.908 and still measures ordering across windows. The AP comparison was computed in the original 25-arm fusion archive. The 42-versus-41 result comes from the separate spatial-policy replay. [AP/recovery table](generated/ap_recovery.csv) · [Source archive definitions](../STATISTICAL_ANALYSIS.md#ap-and-physical-recovery-rank)

Rebuild all new public tables with `python research/phase4/replay_statistics.py`. Use `--check` for verification and `--figures` to render the duplicate and cohort figures. Inputs and LF-normalized fingerprints are recorded in the [replay JSON](generated/statistical_replay.json).
