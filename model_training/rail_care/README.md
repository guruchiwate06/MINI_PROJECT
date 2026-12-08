# RAIL-CARE pilot

Run the score-only experiment in the existing scientific Python environment on the RTX 5070 laptop. NumPy, pandas, SciPy and scikit-learn are required. No model training or raw media access is needed for this replay.

```powershell
python model_training/rail_care/run_fusion.py --output "$env:TEMP/rail-care-v0-fusion"
```

Use a fresh output directory. The runner verifies the pinned clean score archives, verifies each stress artifact against its archived manifest, checks matching RF/TRACK-OT++ observations and reproduces the archived clean referral results before writing summaries. It checks that the adaptive gate gives the same held-out referral results as RF under camera removal. The output contains per-list results, per-site outcomes, aggregate tables and a protocol file with input and output hashes.

The current runner covers the deterministic gate, availability ablation, the clean fixed-workload comparison and archived camera stress. Follow the [analysis plan](../../research/PREREGISTRATION.md) and [experiment registry](../../research/EXPERIMENT_REGISTRY.csv) for the remaining studies. Record departures from the analysis plan with their rationale.

## Reliability controls

Run the [v0.1 reliability controls](../../research/RAIL_CARE_CONTROL_PROTOCOL.md) with `--controls`. The controls use a single pass, three referrals and 5 m matching tolerance across the same four camera conditions.

```powershell
python model_training/rail_care/run_fusion.py --controls --output "$env:TEMP/rail-care-v01-controls"
```

The runner checks all original v0 arms at this endpoint before writing the new results. The controls add development and test mean-weight records and one result for each fixed permutation seed.

## Unified inspection benchmark

The [analysis protocol](../../research/INSPECTION_BENCHMARK_PROTOCOL.md) freezes the existing primary workload, spatial-control settings and matched-test DR-Train comparison. Run the score-only spatial study in the existing Python environment.

```powershell
python model_training/rail_care/run_spatial_benchmark.py --output "$env:TEMP/rail-vivid-spatial"
```

For DR-Train, begin with the publisher ZIP directory and reconstruct a provenance manifest from the local files. With the complete official ZIP available, add `--archive` to check the publisher's full size and MD5. Give each command a fresh output path.

```powershell
python model_training/rail_care/dr_train_canonical_inventory.py --output "$env:TEMP/dr-train-publisher.json"
python model_training/rail_care/dr_train_reconstruct.py E:/DR_Train --output "$env:TEMP/dr-train-provenance"
python model_training/rail_care/dr_train_validate_manifest.py E:/DR_Train --input "$env:TEMP/dr-train-provenance" --output "$env:TEMP/dr-train-waveform-qc"
```

The reconstruction keeps the local file registry and traversal paths on the training machine. The numeric QC stage checks selected MAT waveforms, GPS shape, coordinates and time order. External benchmark eligibility also requires a validated maintenance crosswalk and the frozen traversal-group split.
