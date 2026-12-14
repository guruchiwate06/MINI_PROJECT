# Test exposure register

| Exposure or dependency | Available before V2 | Permitted use |
| --- | --- | --- |
| Phase V one-pass, three-referral result | Local 42/81, moving average 41/81, raw blend 36/81, RF and RAIL-CARE 28/81, TRACK-OT++ 10/81 | Historical baseline and motivation |
| Phase IV sensitivity analysis | Secondary grid, budget, tolerance, pooling and exact-selector results | Protocol design and context |
| Original RF/TCN validation scores | Pinned files, possible earlier use in early stopping or fusion tuning | Historic blend and development comparisons |
| V2 fitting | Outer train waveforms and labels; joint inner held-out predictions | Fit vibration models and stack |
| V2 development | Outer validation features and known reference events | Freeze the challenger and checkpoint digests |
| V2 held-out replay | Previously exposed corridor; separate traversal and site folds within each fit | Estimate retrospective comparison under the frozen rule |
| Independent physical targets | No new qualifying corridor supplied | Independent confirmation remains open |

Code for the first fixed ladder was pushed at `a8c998b667fdb6bba811bd717680af66fb3d5029`. The development process verifies and reads only outer validation prediction files. The shared metadata file contains multiple partition labels, and the development runner filters it to the fitting and target partitions. The held-out runner verifies the completed development outputs and temporal checkpoint digests before opening archived test predictions. The operation is an auditable replay, with no claim that historic test results were unknown.

The RTX development run locked `v2_confidence_gate_smooth` before the held-out replay on December 10, 2026. The 51-arm test replay ran once and completed from 21:59:34 to 22:04:29 IST. The experiment registry includes the supplementary feature sensitivity check as validation-only, outside the frozen primary selection. [Development lock](evidence/development/freeze.json) · [Held-out provenance](evidence/heldout/heldout.json)
