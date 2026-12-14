# Error complementarity

Marginal totals alone cannot establish joint recoverability. Local adjustment recovers 42 and moving average recovers 41 of the same 81 opportunities. Their union can contain anywhere from 42 to 81 based on these marginals, with an overlap from 2 to 41. Under exact selection the two 42-hit arms could overlap on 3 to 42 opportunities. These are combinatorial bounds.

The V2 replay pairs each match on fold, seed, selected traversal, selector and site ID. It records both hit, reference only, comparator only and neither. Reports contain per-site aggregate counts and retain no predicted coordinates or lists. Compare local and moving-average contributions against one another and against the raw blend. A descriptive oracle union pools successful lists and can exceed the workload available to one policy. Treat the union only as an overlap diagnostic.

| Comparator against local RF + TCN | Policy | Both hit | Comparator only | Local only | Neither |
| --- | --- | ---: | ---: | ---: | ---: |
| Moving-average RF + TCN | Greedy | 24 | 17 | 18 | 22 |
| Moving-average RF + TCN | Exact | 25 | 17 | 17 | 22 |
| Local then smoothed RF + TCN | Either | 28 | 16 | 14 | 23 |
| Frozen V2 challenger | Greedy | 21 | 15 | 21 | 24 |
| Frozen V2 challenger | Exact | 25 | 17 | 17 | 22 |

Both selectors give 59/81 for the retrospective union of the historical local and smoothed lists. The two-stage method obtains 44/81, with the two-hit margin comprising 16 newly matched opportunities and 14 that the original local method recovered alone. Its site-level changes range from −6 to +4. Dropping one physical site at a time produces net paired differences from −2 to +8, so the modest advantage is sensitive to site composition.

The temporal challenger has mean Spearman correlation 0.632 to the archived local scores across eligible cells in each primary list. Local then smoothed RF + TCN has correlation 0.752 to the same reference.

[Paired held-out aggregates](evidence/heldout/paired_primary.csv) · [Paired aggregate implementation](../../model_training/rail_care/run_track_ot_v2.py)
