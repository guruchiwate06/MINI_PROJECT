# V2 baseline comparison

The primary benchmark is one traversal, three referrals, a fixed 5 m grid and 5 m inclusive tolerance with unique site assignment. Each score source uses the same greedy and exact additive policies. The 81 opportunities consist of nine documented sites observed repeatedly across holdouts and seeds.

| Score source | Greedy hits | Exact hits | Greedy hits per list | Greedy hit per referral | Greedy matched MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived RF + TCN, local then smoothed | **44/81** | **44/81** | 1.630 | 54.3% | 2.19 m |
| Archived RF + TCN, smoothed then local | 43/81 | 43/81 | 1.593 | 53.1% | 2.44 m |
| Archived local RF + TCN | 42/81 | 42/81 | 1.556 | 51.9% | 2.71 m |
| Archived smoothed RF + TCN | 41/81 | 42/81 | 1.519 | 50.6% | 2.33 m |
| V2 RF with local adjustment | 41/81 | 37/81 | 1.519 | 50.6% | 2.78 m |
| V2 validation challenger, smoothed confidence fusion | 36/81 | 42/81 | 1.333 | 44.4% | 2.20 m |
| Archived raw RF + TCN | 36/81 | 36/81 | 1.333 | 44.4% | 2.84 m |
| Archived Random Forest | 28/81 | 28/81 | 1.037 | 34.6% | 2.87 m |
| RAIL-CARE | 28/81 | 29/81 | 1.037 | 34.6% | 3.01 m |
| Archived TCN | 22/81 | 22/81 | 0.815 | 27.2% | 2.67 m |
| Original TRACK-OT++ | 10/81 | 14/81 | 0.370 | 12.3% | 3.08 m |

There were 27 lists per method per selector, with 81 submitted referrals. Match-level error uses recovered events only. The V2 challenger had mean window AP/AUC 0.399/0.870 and segment AP/AUC 0.522/0.896. The archived local RF + TCN had 0.439/0.871 and 0.671/0.919. Applying local adjustment and then smoothing kept the same window results and yielded 0.659/0.926 at segment level. Archive training resources remain outside the matched new-model resource comparison.

On the outer validation partition, the challenger reached 27/27 with greedy and 17/27 with exact selection. Local RF + TCN reached 16/27 under both. The V2 challenger tied the smoothed equal-weight blend on the validation tie-break metrics. The frozen lexicographic rule selected the confidence arm.

[Development summary](evidence/development/summary.csv) · [Held-out summary](evidence/heldout/summary.csv) · [Frozen choices and checkpoints](evidence/development/freeze.json)

![Greedy and exact site recovery under the primary fixed workload](figures/primary_site_recovery.png)
