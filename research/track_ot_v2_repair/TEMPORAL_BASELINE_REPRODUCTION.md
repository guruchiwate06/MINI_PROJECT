# Temporal baseline reproduction

The parent V2 release at `75c068c` reported 0.091 mean window AP and 0.485 AUC for its compact BCE encoder. Its confidence-fused smoothed pipeline recovered 36/81 greedy and 42/81 exact. The archived local-then-smoothed RF + TCN recovered 44/81 under either selector.

The repair verifies all 20 waveform fingerprints against the canonical metadata, joins the pinned window IDs, checks each historical compact checkpoint SHA, reloads its weights and independently refits the same compact eight-epoch BCE control. A logit mismatch stops the factor comparison. The ordered primary replay also requires the three historical references to reproduce.

[Parent evidence verifier](../track_ot_v2/check_evidence.py) · [Parent held-out tables](../track_ot_v2/evidence/heldout/) · [Repair runner](../../model_training/rail_care/run_v2_temporal_repair.py)
