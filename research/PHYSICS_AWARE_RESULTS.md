# Physics-aware vibration baselines

The frozen controlled replay ran on the RTX 5070 laptop's CPU. It used 18,775 cached feature rows and a 66-feature schema. Each fold verified the test cohort against the seed-42 RF snapshot. The scalar scores use a train-only median and interquartile range, with larger raw values prioritized. Logistic regression standardizes eligible labeled training windows and fits a fixed balanced model with C = 1. The six scalar arms and logistic baseline each supply one fit per fold. [Protocol](../model_training/rail_care/evidence/physics_baselines/protocol.json)

| Rule | K = 3, 5 m, one pass (/27) | Mean window AP across three folds |
| --- | ---: | ---: |
| Axle RMS | 9 | 0.151 |
| Bogie RMS | 3 | 0.139 |
| Body RMS | 1 | 0.095 |
| Axle peak-to-peak | 6 | 0.134 |
| Maximum axle/bogie crest factor | 1 | 0.071 |
| Axle high-band fraction | 3 | 0.117 |
| Balanced logistic, 66 features | 9 | 0.303 |
| Archived RF seed 42 | 9 | 0.398 |

At 10 m tolerance and the same workload, the RF, logistic and axle RMS arms recover 16, 15 and 10 of 27. Any pooled control comparison must preserve the one-fit-per-fold interpretation and RF seed match. The three deterministic arms tied at the primary endpoint because they recovered the same total. Their per-site and alternative-workload outcomes can differ. [Workload table](../model_training/rail_care/evidence/physics_baselines/summary.csv) · [Site table](../model_training/rail_care/evidence/physics_baselines/by_site.csv) · [AP by fold](../model_training/rail_care/evidence/physics_baselines/window_ap.csv)

The raw record is available on the laptop. The six mounting channels were checked against the published source. Target speed from folder names and a nominal GPS grid do not supply measured speed. A distance-domain transform, wavelength interpretation, and transfer of sensor response across vehicles need separately validated positioning, direction, speed and mounting information. Coherence, wavelet energies, sensor-subset retraining and controlled failure-rate comparisons remain open beyond this verified cached-feature control. [Sensor audit](../model_training/research_audit/DATASET_FEASIBILITY.md) · [Data descriptor](https://pubmed.ncbi.nlm.nih.gov/42277081/)

## Nuisance metadata and mounting subsets

The second frozen replay fits separate standardized balanced C = 1 logistic controls using train-only data. The geometry arm uses chainage and latitude/longitude. The operating arm uses nominal target speed and direction. The combined arm uses both. Each mounting arm uses 22 archived features from its two channels. These labels are excluded as input features: site identity, target location, timestamps, and run identity. Test score cohorts and RF seed-42 reference counts were verified at all three tolerances.

| Control | 5 m | 10 m | 15 m | Mean window AP |
| --- | ---: | ---: | ---: | ---: |
| Geometry only | 6/27 | 9/27 | 9/27 | 0.168 |
| Nominal conditions only | 2/27 | 3/27 | 3/27 | 0.089 |
| Geometry and conditions | 6/27 | 9/27 | 9/27 | 0.170 |
| Axle features | 6/27 | 11/27 | 13/27 | 0.285 |
| Bogie features | 6/27 | 10/27 | 13/27 | 0.273 |
| Body features | 4/27 | 5/27 | 7/27 | 0.089 |
| Archived RF seed 42 | 9/27 | 16/27 | 16/27 | 0.398 |

The geometry result shows that simple nuisance rankings recover several documented sites under this site-informed route protocol. This motivates recording metadata-only controls alongside learned scores. One cohort cannot identify a causal mounting effect or eliminate all possible location shortcuts. [Verified result table](../model_training/rail_care/evidence/nuisance_controls/summary.csv) · [By fold](../model_training/rail_care/evidence/nuisance_controls/by_fold.csv) · [Protocol](../model_training/rail_care/evidence/nuisance_controls/protocol.json)
