# TRACK-OT++ V2 experiment protocol

The pilot uses the pinned Rail-VIVID combined traversal and site splits from Phase V. Historical outcomes from this corridor were already known before implementation. Use the three frozen folds and seeds 42, 43 and 44. DR-Train has no qualifying independently surveyed waveform-to-track target for this endpoint. [Phase V evidence](../submission/FINAL_STATISTICAL_AUDIT.md)

## Locked comparison

The primary endpoint is unique site hits on one traversal, three referrals, a 5 m inclusive match radius, and a 5 m grid starting at zero. Referrals must be strictly more than 20 m apart. Within each grid, all arms use the same fully observed cells, intersected across the three prepared held-out traversals. Use the published maximum-cardinality, minimum-distance assignment to score each list. Greedy is the primary selector. Every arm also uses exact maximum additive score with the same cardinality and exclusion. These are label-blind selectors.

Fit physics controls and waveform models on the outer train partition. The waveform normalizer uses only the rows presented to a fit, including within each inner fit. The fixed TCN schedule has eight epochs, with no label-driven checkpoint choice. Fit the regularized fusion head on predictions from joint purged inner folds, holding out a traversal group and physical sectors simultaneously. Discard observations supported within 20 m of an inner sector boundary separating fit and predicted groups. Leave rows with unavailable cross-fits out of the stack. Archive fits and legacy validation-selected blend weights retain their original lineage.

Run the outer validation replay first. Select one V2 challenger by pooled greedy site hits, then minimum matched localization MAE and lexicographic arm name. Retain it only if the hit count strictly exceeds archived local RF + TCN. Commit the runner, exact settings and comparison rules before executing. The development output records a checksum of each table and temporal checkpoint. Evaluate all frozen arms once on the same held-out cohort for controls, regardless of who leads. An alternate arm leading on exposed data is descriptive evidence.

The secondary sweep varies budgets 1, 2, 3, 5 and 10, tolerances 5, 10 and 15 m, and all subsets of one, two or three traversals on the primary grid. The grid check includes origins 0, 1.25, 2.5 and 3.75 m at 5 m resolution and 2.5 and 10 m resolutions at origin zero, keeping the primary workload. Grid sensitivity should be interpreted with its eligible site counts because different grids can expose different complete cells. Report per-site paired hit cells, window and segment AP/AUC, matched MAE/p95, referrals, efficiency, rank correlation and measured fitting resources. Brier and ECE for spatially processed scores are score diagnostics.

## RTX 5070 replay

Use the official CUDA environment verified on the designated laptop. Required repository paths are `model_training/rail_care/run_track_ot_v2.py`, the neighboring configuration and the pinned archive protocol. Use the original artifact directory for manifests, verified features and archived predictions. A separate waveform root supplies the reconstructed arrays and `waveform_lineage.json`. Both roots stay on the designated laptop.

```powershell
python model_training/rail_care/prepare_v2_acceleration.py --raw <raw-Rail-VIVID> --prepared <archive>/railvivid_v1 --output <waveforms>
python -u model_training/rail_care/run_track_ot_v2.py --artifacts <archive> --waveforms <waveforms> --part validation --output <development> --checkpoints <checkpoints>
python -u model_training/rail_care/run_track_ot_v2.py --artifacts <archive> --waveforms <waveforms> --part test --development <development> --output <held-out> --checkpoints <checkpoints>
```

Rerunning a development job uses a fresh output directory and the same private checkpoint directory. A matching completed epoch is reused. Report differences in sample or artifact hashes as a lineage failure before drawing comparisons. Keep per-window predictions, dimensional sensor arrays and checkpoints local. Publish aggregate tables and a checksum manifest.

The verification host used Python 3.11.17 with PyTorch 2.11.0+cu128 and CUDA capability 12.0. The reconstruction command independently restored all 9,401,255 rows from the recorded source files on the RTX laptop. Its acceleration array fingerprints match the historical preparation manifest. Preserve the original development lineage JSON byte representation for any inspection of the published lock.

## Interpretation

The 50/81 target is a planning reference. Seeds and repeated traversals share the same nine physical sites. They support paired descriptions and stability checks across the recorded conditions. Independent confirmation requires separately surveyed physical sites outside this evaluated corridor.
