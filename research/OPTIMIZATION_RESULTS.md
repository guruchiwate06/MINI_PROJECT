# Referral optimization results

Exact selection increased the summed detector score or tied greedy on every equal-cardinality comparison. Its site recovery depended on the score rule, budget and matching tolerance. Under the historical one-pass, three-referral setting, the best result was 42 of 81 repeated site opportunities, shared by local RF + TCN and exact selection on moving-average RF + TCN. At three passes and 10 m tolerance, local RF + TCN recovered 22 of 27 opportunities, ahead of the 19 of 27 from the equal RF + full TRACK-OT++ blend under the same grid, exclusion and budget. These are retrospective comparisons on nine physical sites from one corridor. [Matched results](../model_training/rail_care/evidence/referral_optimization/summary.csv) · [Replay protocol and hashes](../model_training/rail_care/evidence/referral_optimization/protocol.json)

## Matched endpoints

Each cell counts one-to-one matches. All policies filled three slots per list. Both comparisons use the 5 m grid at zero origin and exclude referral pairs at or within 20 m. The one-pass comparison has 27 lists and 81 covered site opportunities for each model and policy. The three-pass comparison has nine lists and 27 opportunities for each. The difference in denominators reflects enumeration of every pass subset within the same folds and seeds.

| Frozen score rule | One pass, 5 m tolerance greedy / exact / coverage | Three passes, 10 m tolerance greedy / exact / coverage |
| --- | ---: | ---: |
| RF | 28 / 28 / 14 | 14 / 14 / 14 |
| RF + TCN, validation-selected mean | 36 / 36 / 18 | 16 / 16 / 16 |
| RF + TCN, local adjustment | 42 / 42 / 18 | 22 / 22 / 17 |
| RF + TCN, 10 m moving average | 41 / 42 / 34 | 16 / 15 / 15 |
| Full TRACK-OT++ | 10 / 14 / 12 | 10 / 11 / 12 |
| RF + full TRACK-OT++, equal weights | 23 / 24 / 12 | 19 / 19 / 16 |
| RAIL-CARE | 28 / 29 / 13 | 17 / 17 / 17 |

The replay independently recomputed maximum-cardinality matches and minimum total localization error, then checked both against the frozen bounded scorer. It reproduced all seven historical primary greedy totals and the equal-fusion 19 of 27. Localization error per match is undefined for lists with zero matches. [Mathematical framework](MATHEMATICAL_FRAMEWORK.md) · [Per-site counts](../model_training/rail_care/evidence/referral_optimization/by_site.csv)

## When exact selection changes recovery

Each comparison cell holds the model, pass count, budget, tolerance and geometry fixed, then sums matches across the same repeated lists. The main grid contains 315 cells across seven score rules, three pass counts, five budgets and three tolerances. The full design adds 84 cells from one-factor geometry checks. Counts are descriptive. Models, tolerances, grids and pass subsets reuse data.

| Pairwise comparison | Main grid wins / ties / losses | Full design wins / ties / losses |
| --- | ---: | ---: |
| Exact versus greedy | 55 / 218 / 42 | 94 / 251 / 54 |
| Coverage versus greedy | 71 / 27 / 217 | 83 / 28 / 288 |
| Exact versus coverage | 230 / 29 / 56 | 306 / 33 / 60 |

At the primary endpoint, exact beat greedy in four of seven cells and tied in three. Coverage beat greedy for full TRACK-OT++ and trailed in the other six. On the main grid, exact minus greedy ranged from eight fewer to 22 more matches per cell. For example, on moving-average RF + TCN at one pass and 5 m tolerance, exact achieved 64 of 81 at five slots and 56 of 81 at ten slots. Exact chooses a separate list at every budget, so the larger list can replace earlier referrals. Local adjustment led the one-pass, three-slot greedy comparison, while the moving average led it at one, two, five and ten slots. [Matched results](../model_training/rail_care/evidence/referral_optimization/summary.csv)

The mean exact-minus-greedy additive score gap per list at the primary endpoint was 0.00617 across the seven score rules. The largest primary arm mean was 0.03076 for full TRACK-OT++, with four more matches. RF + TCN with local adjustment had a zero mean score gap and equal recovery there. Across the main grid, the gap averaged 0.02662 weighted by evaluated list count and reached 0.26645 in the largest cell mean. These comparisons use sums of frozen scores within a matched list. The scores lack a common calibration across model rules, and the additive objective has no guarantee of improving site recovery. [Matched results](../model_training/rail_care/evidence/referral_optimization/summary.csv)

All three policies filled every requested list across the 399 cells, including all ten-slot lists. Each policy had 8,883 list evaluations counting reuse across tolerance values. All compared lists had equal cardinality, so the equal-cardinality score gap had no null cells. Synthetic tests cover shortfalls when a greedy choice blocks a feasible full list. On the RTX 5070 host, the median of the seven primary arm medians was 0.031 ms for greedy, 0.143 ms for exact and 0.295 ms for coverage. The timer covered the selector function, including internal search and tie handling. Inputs were already scored and segmented, and timing stopped before matching. It measures selection on the host CPU. [Matched results](../model_training/rail_care/evidence/referral_optimization/summary.csv) · [Synthetic tests](../model_training/rail_care/test_referral_selection.py)

## Geometry controls

Uniform spatial selection places referrals near equal-length quantiles of observed support. The random control draws uniformly from feasible, separated triples. At 5 m tolerance each geometry yields one deterministic list and 1,000 random draws, with three covered sites in each fold. The controls depend on geometry and therefore use one row per fold, shared across score models, seeds and pass subsets.

| Fold | Common support (km) | Feasible triples | Uniform matches | Random mean matches per draw | Monte Carlo SE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.380 | 50,116 | 0 | 0.253 | 0.0151 |
| 2 | 0.510 | 134,044 | 0 | 0.179 | 0.0124 |
| 3 | 0.505 | 129,766 | 0 | 0.165 | 0.0123 |

The uniform result is zero of nine covered sites across three lists at 5 m tolerance. The equal-fold random mean is 0.199 matches per three referrals, or 6.6% of covered sites. At 10 m it is 0.403 and the uniform result remains zero of nine. At 15 m the random mean reaches 0.592 and the uniform result is one of nine. Monte Carlo SE measures simulation precision on the fixed geometries. The 3,000 draws provide no additional independent physical sites. [Geometry controls](../model_training/rail_care/evidence/referral_optimization/spatial_baselines.csv)

At the primary pass, budget and tolerance, local RF + TCN under greedy and exact both ranged from 34 to 42 matches over ten grid origins. Under exact, the moving-average rule ranged from 36 to 44. With the original grid, changing the exclusion from 20 m to 10 m lowered local adjustment from 42 to 39 under greedy and to 38 under exact. With 30 m exclusion, it stayed at 42 under greedy and fell to 41 under exact. Rebinning to 10 m, with 5 m tolerance and 20 m exclusion, lowered it to 28 under greedy and 29 under exact. All these settings kept 81 repeated covered opportunities. Rebinning changed the common supported route length from a mean of 0.465 km to 0.460 km. The acquisition proxy multiplies this common-support length by pass count. It uses the retrospective mask built from all three recorded passes and cannot estimate online acquisition performance. [Sensitivity results](../model_training/rail_care/evidence/referral_optimization/summary.csv) · [Fold-level route support](../model_training/rail_care/evidence/referral_optimization/spatial_baselines.csv)

The three checked-in aggregate files match the byte-level hashes in the protocol. It also records a per-list output hash, with the corresponding trace retained on the execution host. Reproduce the complete trace with the pinned input snapshots and a fresh output directory. [Reproduction commands](MATHEMATICAL_FRAMEWORK.md#reproduction) · [Recorded hashes](../model_training/rail_care/evidence/referral_optimization/protocol.json)


## Paired per-list check

The separate paired report traces its source to the per-list digest in the original protocol. Across 8,883 matching records per policy, exact improved recovery in 382, tied in 8,283 and worsened in 218. Score coverage improved recovery in 1,116, tied in 4,802 and worsened in 2,965. At the historical primary setting across seven score rules and repeated fits, exact won seven of 189 paired rows and tied 182, while coverage won 18, tied 81 and lost 90. All three policies filled every recorded list. These row counts include reuse across tolerance and geometry settings and do not provide independent trials. [Paired summary with source digest](../model_training/rail_care/evidence/referral_optimization/paired_policy_summary.json)
