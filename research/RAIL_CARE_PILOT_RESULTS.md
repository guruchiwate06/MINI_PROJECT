# RAIL-CARE v0 pilot results

The RTX 5070 host ran the archived-score replay at `34e7af84161a2e3463ecfdf200b4ce0a1f0108a1`. The [evidence commit](https://github.com/guruchiwate06/MINI_PROJECT/commit/3c4e77a) contains the [summary](../model_training/rail_care/evidence/summary.csv), [per-site outcomes](../model_training/rail_care/evidence/by_site.csv) and [protocol](../model_training/rail_care/evidence/protocol.json). The replay checked the archived clean comparators and RF fallback with the camera removed. The published aggregate hashes match the run manifest, and the nine per-site rows sum to the reported counts for all 640 settings.

## Primary inspection setting

One pass, three referrals and 5 m matching tolerance. Each cell counts matches across 81 opportunities that reuse nine physical sites.

| Camera input to full TRACK-OT++ | RF | RF + full equal | Availability-only | RAIL-CARE | RF + TCN, validation selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 28 | 23 | 23 | 28 | 36 |
| Removed | 28 | 27 | 28 | 28 | 36 |
| Shifted −10 m | 28 | 18 | 18 | 25 | 36 |
| Shifted +10 m | 28 | 27 | 27 | 29 | 36 |

The spread gate recovered five more matches than equal fusion on clean scores and seven more under the −10 m offset. RF alone led the gate by three matches under the −10 m offset. On clean scores, the gate improved recovery relative to RF at sites 6–9, lost matches at sites 3–5 and tied at sites 1 and 2. All three methods that change with the camera stress use the same full detector. The vibration-only references have unchanged inputs across this stress suite.

The results support a fallback and robustness finding against equal fusion. A constant blend matched to the gate's average auxiliary weight and a permutation control for the transport-spread signal are needed to distinguish reliability-specific benefit from simply favoring RF. The one-pass pilot does not evaluate adaptive pass acquisition. Multimodal generalization remains untested on an independent corridor. Modality reliability is already used in adaptive fusion research. The railway-specific contribution would need evidence that independently measured sensor quality improves inspection outcomes under a fixed workload. [Quality-aware multimodal fusion diagnostic](https://www.isca-archive.org/interspeech_2026/moon26b_interspeech.pdf)

## DR-Train inventory

The published DR-Train study used channels 1–5 on both vehicles. The canonical description specifies five channels for LRV4306 and eight for LRV4313, with different mounting layouts. Reproducing the published baseline calls for preserving its five-channel configuration. Future sensor studies should declare vehicle-specific channel maps and account for absent channels. The [inventory utility](../model_training/rail_care/dr_train_inventory.py) reports local availability by vehicle and region and can compare that inventory to a locally available canonical ZIP without extracting it. The manifest compares filenames and should not be used as evidence of valid MAT contents. [Canonical dataset description](https://zenodo.org/records/5816232)
