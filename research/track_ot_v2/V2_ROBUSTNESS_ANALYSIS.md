# V2 robustness analysis

The sweep evaluated budget, tolerance and all recorded traversal subsets on the 5 m grid with origin zero. The one-pass grid checks retained 81 opportunities across all widths and origins. The three-pass combination used 27 opportunities because there was one three-pass subset per fold and seed.

| Sensitivity check | Frozen V2 challenger | Historical local RF + TCN |
| --- | --- | --- |
| Referrals 1, 2, 3, 5 and 10, greedy | 12, 27, 36, 57, 61 out of 81 | 17, 31, 42, 50, 56 out of 81 |
| Match tolerance 5, 10 and 15 m, greedy | 36, 42, 47 out of 81 | 42, 55, 57 out of 81 |
| Two traversals, 3 referrals and 5 m | 49/81 greedy and 50/81 exact | 45/81 under both policies |
| Three traversals, 3 referrals and 5 m | 16/27 under both policies | 18/27 under both policies |
| Three shifted 5 m origins, greedy | 31–36 out of 81 | 37–39 out of 81 |
| 2.5 m and 10 m grids, greedy | 38 and 26 out of 81 | 42 and 28 out of 81 |

Across 50 correlated settings, the challenger wins, ties and loses against the historical local baseline in 11, 7 and 32 greedy settings, and 14, 7 and 29 exact settings. The 44-hit two-stage archived-score treatment has counts of 16, 7 and 27 under greedy and 17, 6 and 27 under exact. Its primary improvement therefore offers a narrow descriptive result. Site recovery is pooled across three prespecified training seeds, while classification, rank and resource outputs identify fold and seed. Treat these counts as sensitivity summaries of shared data.

Exact additive selection can change the entire referral list when the budget changes. This allows nonmonotonic recovery despite an increase in budget. Widening match tolerance for a fixed list cannot decrease maximum-cardinality recovery. The per-site contrasts reflect repeated measurements on one corridor and do not provide a between-corridor variance estimate.

[Operating-point sweep](evidence/heldout/summary.csv) · [Paired site counts](evidence/heldout/paired_primary.csv) · [Rank stability](evidence/heldout/segment_metrics.csv)

![Site recovery across referral budgets](figures/workload_sensitivity.png)
