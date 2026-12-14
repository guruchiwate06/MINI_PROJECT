# Camera shortcut and attribution audit

| Gate | Observed | Status |
| --- | --- | --- |
| Development reviewer packet | RTX 5070 retained the 26 unique JPEGs, coordinator map and two separate reviewer templates | `VERIFIED_COMPLETE` |
| Annotation eligibility | Both templates contain 26 rows and zero filled independent reviews. There are zero eligible matched reviews | `BLOCKED_ANNOTATION` |
| Original camera lineage | Scoped search of Rail-VIVID and prior project folders on the 5070 found no model checkpoint or matching original camera-only predictions and feature cache | `BLOCKED_DATA` |
| Masking/placebo analysis | Needs sealed human review, authentic camera lineage and reconstruction of the unmodified score on the same frames | `BLOCKED_ANNOTATION` and `BLOCKED_DATA` |

The released prediction audit admits 49 of 81 bundles for its recorded use. Missing TRACK variants and bundled fusion scores cannot reconstruct camera-only counterfactuals. Request hashes for the camera encoder and ranker, training and split IDs, exact decode/resizing/normalization and frame/window alignment, and archived original predictions. Require unchanged-score reproduction before inference interventions. [Prediction audit](../phase2/PREDICTION_ARTIFACT_RECOVERY.md) · [Phase II camera audit](../phase2/CAMERA_SHORTCUT_AUDIT.md)

For eligible frames, compare the original score with marker-polygon masking, an equal-area region matched by placement and an artifact-matched perturbation. Freeze masking fill/blur, regions, outcome metrics and row inclusion before scoring. Keep preprocessing and support identical across arms. Report paired effects on scores and, only with sufficient coverage, matched recovery on unchanged candidate support. Stratify by consensus marker visibility, proximity and confidence. Existing evidence that a visual marker is present or that a fusion score changes after shifts cannot establish marker reliance. [Reviewer instructions](CAMERA_REVIEWER_INSTRUCTIONS.md)
