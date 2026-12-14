# V2 ablation results

The fixed comparison uses the same six accelerometer inputs, eight epochs, rows, folds, seeds and spatial treatment when comparing temporal objectives. The single-scale and multiscale encoders each have 1,241 parameters. The physics branch is fitted independently and the learned stack uses predictions from excluded runs and spatial sectors. There were 5,606, 3,586 and 2,821 eligible OOF stacking rows per seed in folds 1, 2 and 3.

## Matched held-out controls

| Temporal arm | Raw greedy | Local greedy | Smoothed greedy | Mean window AP | Mean window AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-scale BCE | 6 | 8 | 3 | 0.091 | 0.488 |
| Multiscale BCE | 6 | 9 | 3 | 0.091 | 0.485 |
| Site-balanced BCE | 5 | 9 | 3 | 0.091 | 0.485 |
| Background ranking | 5 | 7 | 5 | 0.090 | 0.500 |
| Local ranking | 5 | 4 | 1 | 0.085 | 0.464 |

The local objective tied the raw site-balanced BCE control and reduced recovery after either spatial transformation. Smoothed equal RF fusion returned 36 greedy and 42 exact with either BCE or local ranking. Window AP increased from 0.399 to 0.407 in that fusion while physical hits and matched localization MAE were unchanged. OOF stacking and confidence gating also reached 36/42 when smoothed, with the same paired marginal counts against local RF + TCN.

The strongest new-model competitor was the physics RF with local adjustment at 41/81 greedy. Its raw score provided 27/81 and its smoothed score 36/81. The archived RF + TCN scored 36/81 raw, 42/81 with local adjustment, 41/81 smoothed, 37/81 in parallel, 43/81 with smoothing first and 44/81 with local adjustment first. Pure contrast and prominence each reached 36/81 and multiscale smoothing reached 35/81. On these fits, score processing produced a larger change than adding the tested TCN branch or objective.

## Resources

Median original fitting time on the RTX host was 1.40 s for multiscale BCE and 2.26 s for local ranking. Median test-window inference was 23 and 21 ms respectively per fold and seed, excluding waveform reads and referral processing. Peak CUDA tensor allocation was approximately 203 MiB at the median. The V2 forest had a median 21,726 tree nodes and took 0.35 s to refit with 25 ms to score a target fold. Archive fit timing and full model memory were unavailable under this matched environment.

Recoveries, AP, error and resources for the full ladder appear in the linked tables. Interpret changes in localization error with the number of hits because the set of matched sites can change.

[Held-out recovery](evidence/heldout/summary.csv) · [Window metrics](evidence/heldout/window_metrics.csv) · [Segment metrics](evidence/heldout/segment_metrics.csv) · [RTX resources](evidence/heldout/resources.csv)

## Supplementary physics sensitivity

| Raw RF feature set | Greedy development hits | Exact development hits | Mean window AP |
| --- | ---: | ---: | ---: |
| Pinned 66 features | 12/27 | 12/27 | 0.549 |
| 66 plus IQR and MAD | 18/27 | 15/27 | 0.579 |
| 66 plus spectral entropy | 14/27 | 12/27 | 0.532 |
| 66 plus all three summaries | 17/27 | 14/27 | 0.568 |
| IQR, MAD and entropy only | 20/27 | 22/27 | 0.469 |

The 18-feature model produced the most development hits among these RF variants, with a lower mean window AP than the original 66 features. This supplementary check was implemented outside the frozen ladder. Its outcomes cover the small outer validation cohort and are reserved as a hypothesis for independent evaluation. [Supplementary recovery](evidence/physics_development/physics_development.csv) · [Supplementary window metrics](evidence/physics_development/physics_window_metrics.csv)
