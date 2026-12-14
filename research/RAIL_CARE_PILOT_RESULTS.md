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

## Independent validation candidates

| Dataset | What it can evaluate | Evidence needed for full confirmation |
| --- | --- | --- |
| DR-Train | Vibration-based maintenance-region prioritization under purged section-and-time splits | Synchronized imagery and independently surveyed point targets. [Publisher record](https://zenodo.org/records/5816232) |
| AIRCAT | Feature and sensor-ingestion feasibility for a separate 40 Hz onboard sensor stream | The release describes a CSV of inertial, environmental and GPS measurements. Paired imagery and surveyed defect outcomes are undocumented in the release. [Publisher record](https://zenodo.org/records/17607068) |
| OSDaR23 | Camera-to-LiDAR and infrastructure-landmark controls using synchronized sensors | Its 20 annotated object classes support railway perception. A compatible survey of physical defect sites and vibration channels is still needed for the inspection endpoint. [Dataset authors](https://arxiv.org/abs/2305.03001) · [Publisher record](https://digitale-schiene-deutschland.de/en/projects/DataFactory) |
| Railway track surface faults | External visual fault-recognition controls | The release describes a labeled image dataset. The paired vibration and repeated route support needed for fixed-budget inspection are undocumented. [Data paper](https://pubmed.ncbi.nlm.nih.gov/38299101/) |

The surveyed-defect inspection endpoint still needs a compatible external cohort. Record the sensor placement, time synchronization, chainage support, repeat traversals and independent ground-truth survey before reserving the test labels.
