# Unified fixed-budget inspection benchmark results

The [spatial replay](../model_training/rail_care/evidence/spatial_benchmark/summary.csv) used three joint run-and-site holdouts and three model seeds per fold. The RTX 5070 reproduced the original six comparator totals. Each setting below counts repeated opportunities across the same nine physical sites. [Protocol](INSPECTION_BENCHMARK_PROTOCOL.md) · [Per-site outcomes](../model_training/rail_care/evidence/spatial_benchmark/by_site.csv)

## Rail-VIVID

| Score rule | Three referrals, 5 m | Three referrals, 10 m | Three referrals, 15 m | 5 m range over ten origins |
| --- | ---: | ---: | ---: | ---: |
| RF | 28 | 45 | 45 | 22–29 |
| RF + TCN, validation-selected | 36 | 52 | 54 | 31–37 |
| RF + TCN, local adjustment | 42 | 55 | 57 | 34–42 |
| RF + TCN, 10 m moving average | 41 | 46 | 49 | 33–41 |
| RF + TCN, local contrast only | 36 | 55 | 57 | 23–40 |
| Full TRACK-OT++ | 10 | 28 | 38 | 7–14 |
| RAIL-CARE | 28 | 48 | 49 | 19–28 |

Local adjustment beat the unadjusted RF + TCN at nine of ten grid origins. It beat the moving average at five origins and trailed it at five. At the zero origin and 5 m tolerance, the moving average led local adjustment at referral budgets 1, 2, 5 and 10. The highest-ranked spatial rule depends on the workload and grid. Per-site outcomes are descriptive and each grid origin uses the same opportunity set.

The [recorded direction and target-speed analysis](../model_training/rail_care/evidence/spatial_benchmark/speed_direction.csv) has three paired strata. Direction and speed covary, so these rows cannot identify an isolated speed effect or an effect of grade. In the archived full-model replay, AP was 0.325 with both sensors, 0.152 with vibration omitted and 0.270 with vision omitted. Matched vibration-omission results for the RF and TCN models require perturbed inference. [Archived robustness results](../model_training/followup/bounded_robustness_evidence/summary.csv)

## DR-Train

The official ZIP directory contains 30,094 recognized LRV4306 and 11,648 recognized LRV4313 accelerometer files. It lists only channels 1–5 for LRV4306 and has zero same-name accelerometer entries across the two vehicles. The directory was read by byte range. Whole-archive MD5 verification remains pending. [Publisher record](https://zenodo.org/records/5816232) · [Verified directory counts](../model_training/rail_care/evidence/dr_train_canonical_inventory.json)

The RTX 5070 registered 17,959 local sensor files. Of those, 15,958 matched the publisher's filename, length and CRC32 under the listed vehicle. All 1,998 cross-folder copies matched under the other publisher vehicle. Three files had unrecognized sensor-directory names. Collapsing local duplicate payloads identified 696 LRV4306 and 684 LRV4313 candidate traversals with the expected channels and a unique publisher-matched GPS file. Raw waveforms, derived per-file hashes and local path manifests are held on the training host. [Reconstruction aggregate](../model_training/rail_care/evidence/dr_train_reconstruction.json)

The provenance candidates still require decoded waveform and GPS checks and a validated maintenance crosswalk. The archived external AP values belong to the prior local feature cohort. Independent multimodal confirmation requires a new corridor with synchronized sensor observations and surveyed physical targets.
