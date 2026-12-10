# Canonical cohort and eligibility

The runner joins the candidate and numeric QC rows by vehicle, date, both sequence fields, region and direction. It checks the pinned candidate manifest SHA-256 and requires exact equality of the eligible publisher and checkpoint identity sets. It recomputes all Phase II QC aggregates before feature extraction.

| Stage | Count | Basis |
| --- | ---: | --- |
| Publisher candidate keys | 6,873 | Canonical grouped identity, excluding file serial |
| Structural exclusions | 555 | 554 ambiguous sensor/GPS sets, one missing channel |
| Structurally eligible | 6,318 | One expected member per channel and unique GPS |
| Numeric review | 78 | Nine LRV4306 GPS cases, 69 LRV4313 channel-eight cases |
| **Level 1 numeric waveform** | **6,240** | 4,967 LRV4306 and 1,273 LRV4313 |
| Region 4 within Level 1 | 587 | Missing directional layouts |
| Potential route-layout input | 5,653 | Subject to trajectory screening |
| Registered waveform-to-track | 0 established | Requires clock alignment and verified rated waveform geometry |
| **Level 3 maintenance labels** | **0 established** | Requires completed outcome and follow-up linkage |

The descriptor's 7,477 passes and the archive's 6,873 canonical keys describe different upstream units. The private cohort retains member identities, checksums, shapes, GPS timing, vehicle-specific mount and calibration uncertainty. Published layouts lack validated historical revisions. Screened GPS route support can group traversals and provide a speed proxy. Biased route support, common branch paths and shared vehicle dynamics limit interpretation.

Phase III hashes complete decoded vectors and uses a normalized-prefix similarity shortlist within matched vehicle, mount and length. It excludes implicated traversals from the label-free evaluation. Shifted, reversed, warped or truncated reuse can escape this check. Sequence pairs may span regions. Calendar-date blocking keeps the whole day together and limits acquisition leakage, while preserving information about repeated routes and vehicles.

[Canonical membership evidence](../../model_training/rail_care/evidence/dr_train_phase2_archive/publisher_pass_eligibility.json) · [Phase II numeric QC](../phase2/DR_TRAIN_CANONICAL_NUMERIC_QC.md) · [Waveform protocol](WAVEFORM_FEATURE_PROTOCOL.md)
