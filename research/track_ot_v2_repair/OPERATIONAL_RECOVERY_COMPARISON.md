# Operational recovery comparison

At one traversal, three referrals, the 5 m grid and 5 m tolerance, compare the repaired candidate with the frozen V2 challenger, the candidate’s matched RF and the 44/81 local-then-smoothed archived RF + TCN reference. Both selectors use strict greater than 20 m separation and the published observed-support policy. Match sites one to one with the same physical-coordinate matcher. The exact selector optimizes summed scores on feasible candidate sets.

| Method, one traversal | Greedy | Exact | Greedy matched MAE |
| --- | ---: | ---: | ---: |
| 18-feature RF, local then smooth | **47/81** | **47/81** | 2.03 m |
| Frozen narrower TCN and 18-feature RF blend, local then smooth | 44/81 | 44/81 | 2.08 m |
| Archived RF + TCN, local then smooth | 44/81 | 44/81 | 2.19 m |
| Historical local RF + TCN | 42/81 | 42/81 | 2.71 m |
| Original frozen V2 | 36/81 | 42/81 | 2.20 m |

Every primary method in the table submitted 81 referrals over 27 lists. Matching error describes recovered sites only.

| Secondary condition | 18-feature RF | Frozen repair | Archived local then smooth |
| --- | --- | --- | --- |
| 2.5 m grid, greedy / exact | 41 / 38 | 41 / 38 | 49 / 49 |
| 5 m grid at 2.5 m origin, greedy / exact | 40 / 39 | 39 / 39 | 46 / 46 |
| 10 m grid, both policies | 27 | 31 | 26 |
| 10 m tolerance in primary grid, both policies | 48 | 45 | 49 |
| 15 m tolerance in primary grid, both policies | 51 | 50 | 55 |
| Two traversals, greedy / exact | 54 / 54 | 50 / 50 | 43 / 44 |
| Three traversals, both policies | 18/27 | 16/27 | 16/27 |

Each row uses the same support for its methods. The 47-hit RF leads the primary workload among the replayed arms. Its advantage does not persist across all grids or tolerances. The two-traversal results use a distinct acquisition workload. [Full operational table](evidence/heldout/summary.csv)
