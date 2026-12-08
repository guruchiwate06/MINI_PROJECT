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
