# Data and label alignment audit

The pinned waveform source is 20 six-channel Rail-VIVID arrays at a configured 2 kHz. The preparation code extracts 1,000 native samples per window at a 500-sample stride. The window label is based on the GPS midpoint’s distance from documented points. The positive threshold is 6 m and the ambiguous buffer extends to 18 m. Binary fits exclude ambiguous windows. These location labels are proxies for vibration events. The audit does not establish impact timing from independently synchronized track surveys.

The existing combined split manifests enforce disjoint runs and positive sites. The repair matches window identity, label, run and chainage/support fields with pinned predictions, verifies sample bounds and channel order, and rejects unsorted or duplicate waveform IDs. Forest features join by the same window identity. Waveform normalization uses training-window moments. All seeds of a fold must retain identical training and target row order.

The shared implementation applies sigmoid to the head logits for scoring. The transparent shift for class-balanced treatments adjusts for the imposed prior before sigmoid and is documented in the fusion report. The classwise loss, mean scores, confusion counts and logit dispersion support checks for collapse and inversion. The class labels and sample shape also have synthetic alignment tests.

[Original preparation](../../model_training/railvivid/prepare.py) · [Synthetic checks](../../model_training/rail_care/test_v2_temporal_repair.py) · [Repair engine](../../model_training/rail_care/v2_temporal_repair.py)

| Fold | Train positive | Train negative | Validation positive | Validation negative | Negative/positive in training |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 454 | 6,518 | 20 | 65 | 14.36 |
| 2 | 454 | 4,032 | 21 | 404 | 8.88 |
| 3 | 449 | 3,544 | 22 | 430 | 7.89 |

Each fit retained 13 training traversals and five positive training sites. The checked waveform hashes, labels, ordering, archive IDs and score linkage agreed. [Per-fit audit](evidence/development/alignment_audit.csv)
