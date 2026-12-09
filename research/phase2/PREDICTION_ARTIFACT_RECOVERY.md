# Prediction artifact recovery

Forty-nine of 81 archived clean prediction bundles passed the original published checks. Generic OT, no drift, vibration-only and no cross-run account for the 32 unavailable bundles. The RTX 5070 preflight found 94 conventional model/checkpoint files, zero TRACK-OT checkpoints, and neither the exact archived camera-only score bundle nor its original DINOv2 cache. The available-input workload study covers 13 arms on paired support.

For recoverable checkpoints, preserve model config, fold, seed, observation order, alignment and feature cache IDs. Verify split, cohort and prediction digests and match archived metrics before labeling a replay exact. Document any separately regenerated predictions under a new attempt ID. DINOv2 and any applicable ResNet snapshots need independent provenance, as do derived late-fusion scores. Additional team backups still require access to their original artifacts.

[Historical pin registry](../../model_training/followup/fixed_referral_complementarity_evidence/protocol.json) · [Available workload provenance](../../model_training/rail_care/evidence/frozen_workload_available/protocol.json)
