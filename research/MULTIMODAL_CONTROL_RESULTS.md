# Multimodal controls and calibration

The strongest bounded claim concerns the operational comparison. The full model alone obtains 10/81 at the frozen 5 m primary setting, and equal RF plus full TRACK-OT++ obtains 23/81. At three passes and 10 m, equal fusion obtains 19/27, compared with 14/27 for RF and 22/27 for locally adjusted RF + TCN. The fusion gain over RF is conditional. [Matched comparisons](OPTIMIZATION_RESULTS.md)

| Control | Matched archive observation | Scope |
| --- | --- | --- |
| Full model missing vibration or vision | AP 0.325 clean, 0.152 missing vibration, 0.270 missing vision | Nine fits and matched inputs. Cross-model channel-failure inference remains open. |
| Synthetic camera shift | AP 0.280 at −10 m and 0.337 at +10 m | Nominal shift response. Physical correspondence error requires independent landmarks. |
| DINOv2 vision and fusion | AP 0.128 vision, 0.340 equal fusion, 0.407 validation-weighted fusion, 0.396 RF | Common historical window cohort. Zero retained alerts at its bounded validation operating point. |
| Within-run DINOv2 reassignment | AP 0.072 vision and 0.397 validation-weighted fusion | Positional information diagnostic with frozen classifier weights. |
| Raw full view and geometric lower crop | AP 0.114 and 0.095 | Crop can retain numbered cones. It does not isolate a verified marker-free channel. |
| Adaptive gate controls | 28/81 compared with frozen mean weight 29 and within-traversal shuffled mean 28.229 in the 1,000-draw clean replay | Conditional null on the archived data, without a verified reliability sensor. |
| One- vs three-site calibration | Mean validation support 0.633 vs 1.277 km, each produced zero bounded test alerts | Calibration site structure and exposure changed together. Report both. |

The camera AP diagnostics use their named historical snapshots and alignment method. Missing matched list replays are explicitly tracked because the public checkout lacks the original vision window traces and a source-identical copy was not found on the laptop. The annotated marker masks, surveyed pair correspondences, camera condition labels and matched corruptions across major model families are open. [Full-model stress](../model_training/followup/bounded_robustness_evidence/summary.csv) · [DINOv2 replay](../model_training/followup/vision_bounded_evidence/summary.csv) · [Raw camera](../model_training/followup/followup_camera_evidence/summary.csv) · [Calibration](../model_training/followup/rf_multisite_5070_evidence/summary.csv) · [Original gate controls](RAIL_CARE_CONTROL_RESULTS.md) · [Clean 1,000-draw replay](../model_training/rail_care/evidence/clean_block_permutations/protocol.json)
