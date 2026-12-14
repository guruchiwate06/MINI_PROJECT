# Complete research inventory

Phase V branches from `5ae6e45346c4b93ed34f8560e25f1c6d367dade0`. The baseline release and research history are preserved. The audits examined selection and matching source, the spatial runner, the TRACK-OT++ encoder and warp, archived validation/test fingerprints, per-site/arm tables, CITEF ratios, DR-Train numeric and duplicate outputs, and later admission and publication reports.

| Lineage | Hypothesis and verified disposition | Place in release |
| --- | --- | --- |
| Early dataset and splits | Baselines demonstrate learnable signal, but local GPS/location and adjacent windows can carry acquisition and target context. Earlier scores belong to their original guarded or exploratory splits. | Supplement and limitations |
| RF, CNN, TCN and SSL-TCN | Compare feature-based, learned temporal and self-supervised scores. Fusion and AP gains change across arms and workloads. Archived validation selects the main RF + TCN blend. | Baseline methods and AP-to-recovery analysis |
| TRACK-OT++ | Geometry-aware transport, monotone drift, fusion and cross-run objectives were tested. Full variant has 10/81 primary greedy matches. RF plus full branch at three passes and 10 m gives 19/27 versus 22/27 local RF + TCN. Its perturbation findings are conditional. | Simple primary result and complete supplement |
| RAIL-CARE | Reliability-adaptive fusion did not clear fixed-weight and shuffled controls on the primary clean replay. | Negative comparison and supplement |
| Workload benchmark | Common-support score-only lists and matched site recovery yield different model ordering from AP. The exact policy ties local and moving average. | Main contribution |
| Optimization and simulation | Ordered additive optimization can improve score without improving realized recovery. Coverage and decision-aware objectives were conditional or inconclusive. Synthetic layouts establish objective behavior only. | Method, comparison and supplement |
| CITEF | Narrow spatial wavelength improves paired contrast in both symptom-selected intervals across four runs. No complete negative survey. | Brief independent physical result and supplement |
| Canonical DR-Train | Reconstructed and numerically screened waveforms support duplicate-controlled label-free ranking. Four temporal/route/vehicle perturbation mechanisms summarize signal stability. Real maintenance labels and validated spatial registration remain absent. | Brief provenance result and supplement |
| Phase IV independent array audit | All five decoded channels and GPS agree across 35 candidate pairs. Actual Phase III split has zero crossings; randomized grouping sometimes separates known pairs. | Reproducibility contribution and supplement |
| Camera review and external validation | The human packet was reverified on the RTX 5070. Model interventions require original scoring lineage. The independent field evaluator passed fixtures and currently has zero eligible new field datasets. | Limitations and human-action handoff |

[Historical experiment registry](../HISTORICAL_EXPERIMENT_REGISTRY.csv) · [Phase II experiment registry](../phase2/EXPERIMENT_REGISTRY.csv) · [Phase III results](../phase3/README.md) · [Phase IV evidence matrix](../phase4/CLAIM_EVIDENCE_MATRIX.md) · [Initial branch and tree audit](../REPOSITORY_AUDIT.md)
