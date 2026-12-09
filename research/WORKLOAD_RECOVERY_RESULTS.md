# Workload and acquisition results

At the historical setting of one traversal, three referrals and 5 m tolerance, 42/81 local RF + TCN, 41/81 moving average, 36/81 unadjusted RF + TCN and 28/81 RF achieve different recoveries at equal list size and common support. Axle RMS in the single-fit-per-fold comparison ties logistic regression and RF seed 42 at 9/27. Exact additive selection ties the locally adjusted and moving-average rules at 42/81. Geometric controls give 0/9 uniform matches and 0.597 total expected random matches across the three distinct fixed geometries. [Spatial results](INSPECTION_BENCHMARK_RESULTS.md) · [Physical controls](PHYSICS_AWARE_RESULTS.md) · [Spatial optimization](OPTIMIZATION_RESULTS.md)

## Same workload and tolerance across acquisition counts

Each row fixes K = 3, δ = 10 m, d = 20 m and the origin-zero 5 m grid. The per-list mean common support is 0.465 km for all cells. The acquisition proxy is that distance multiplied by the number of passes. The three-pass analysis has fewer distinct subsets per fit. Each denominator counts repeated site opportunities.

| Passes | Lists per arm | Support km acquired per list | RF matches | Local RF + TCN | Equal RF + TRACK-OT++ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 27 | 0.465 | 45/81 | 55/81 | 47/81 |
| 2 | 27 | 0.930 | 51/81 | 57/81 | 51/81 |
| 3 | 9 | 1.395 | 14/27 | 22/27 | 19/27 |

For the local RF + TCN arm, matches per list are 2.04, 2.11 and 2.44. Matches per acquired eligible kilometre by the proxy are 4.38, 2.27 and 1.75. The choice depends on whether the resource is train acquisition, crew visits or recovery. The common support mask uses all three recorded passes. A data-driven online stopping policy would require a predeclared, observable route mask, transducer availability and timing rules. [Matched acquisition results](../model_training/rail_care/evidence/referral_optimization/summary.csv)

## Scope of detector archive

The historical fixed K = 3 artifact compares 25 shared matched score arms over passes and 5/10 m tolerances. The strict wider replay requires the individual clean summaries and validation scores for all affected ablation models and all three seeds. On this laptop the generic transport, no cross-run, no drift and vibration ablation families lack most per-window snapshots. These arms remain in the historical reported comparison, with its aggregate hashes. A wider grid for those arms requires source-identical predictions. Camera-window traces are also unavailable for workload comparison. [Historical comparison](../model_training/followup/fixed_referral_complementarity_evidence/summary.csv)


## Wider replay on the complete-score panel

The RTX 5070 laptop reproduced 78 historical mean recovery and AP cells for 13 retained arms from five complete archived detector families. It then wrote 585 matched cells across RF, CNN, TCN, SSL-TCN, full TRACK-OT++, and the eligible equal-weight and validation-selected RF blends. Each retained model family has all nine fold-seed fits. At one pass, K = 3 and 5 m, the standalone RF, TCN, CNN, SSL-TCN and full TRACK-OT++ recover 28, 22, 21, 14 and 10 of 81 respectively. Validation-selected RF + TCN is best in this panel at 36/81, before the separate local spatial rule. The published summary includes route and acquisition proxies, actual referrals, AP and total localization error. The four incomplete ablation families and camera modes have no fabricated entries. [585 matched cells](../model_training/rail_care/evidence/frozen_workload_available/summary.csv) · [Coverage and exclusions](../model_training/rail_care/evidence/frozen_workload_available/protocol.json)


## Exact trace recovery audit

The 9 December 2026 recovery check verified 49 of 81 pinned fit inputs. It searched the historical RTX 5070 checkout, linked worktrees, relevant backup archives and accessible recovery locations, the Git object inventories, and the checked local source archives. The 32 missing inputs are eight fits each for vibration-only, generic transport, no-drift and no-cross-run TRACK-OT++ variants. The original DINOv2 score trace and hash-pinned cache were also absent from these sources. Source configuration and compute logs are preserved. The original window-level observations cannot be reconstructed from aggregate metrics. Authentic later inference or retraining has a separate lineage because the strict replay pins checksums for predictions and metric files, including recorded inference timings in historical payloads. [Input pins](../model_training/followup/fixed_referral_complementarity_evidence/protocol.json)
