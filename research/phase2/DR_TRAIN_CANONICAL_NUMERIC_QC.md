# DR-Train canonical waveform quality-control protocol

Start from the byte-verified repaired archive and the private publisher membership manifest pinned in the previously released eligibility report. Include all 6,318 unambiguous canonical traversals. Keep the remaining 555 structural failures visible in the eligibility report. Validate each expected acceleration channel and one GPS member. Archive reads verify per-member ZIP CRC. The MAT criteria match the earlier study: numeric finite acceleration shaped as a vector with at least 256 samples and GPS with at least two observations, valid coordinate bounds and ordered timestamps with positive duration. Neither a numeric pass nor a metadata match establishes sensor calibration or the condition of the track.

Each 100-traversal checkpoint records private per-pass outcomes and sensor-file content hashes. It is safe to resume against the same archive, input manifest, runner and dependency versions. The aggregate release records vehicle, region and channel counts and cross-traversal exact waveform reuse. Review repeat digests and independent acquisition groups before final training splits. Do not publish the private member rows or raw archive data.

```powershell
python model_training/rail_care/run_dr_train_canonical_numeric_qc.py --archive <verified-rebuilt.zip> --manifest <publisher-pass-manifest.jsonl> --output <private-run-directory>
```

This protocol precedes the full cohort results. The prior figure of 1,334 passes came from the smaller reconstructed local cohort. The canonical membership result is separate.

[Verified archive and membership](../../model_training/rail_care/evidence/dr_train_phase2_archive/) · [Canonical QC implementation](../../model_training/rail_care/run_dr_train_canonical_numeric_qc.py) · [Label eligibility](DR_TRAIN_LABEL_PROTOCOL.md)

## Completed run on 10 December 2026

The RTX 5070 completed all 6,318 eligible traversals and published the aggregate at commit `9cbc34e33c7eb8af03b0ae02069fa602ec9e7719`. An independent check reconciled totals by vehicle, region and sensor against the cohort report and verified the publisher MD5, manifest, inventory and runner fingerprints recorded in the evidence.

| Vehicle | Eligible | Numeric pass | Review | Review cause |
| --- | ---: | ---: | ---: | --- |
| LRV4306 | 4,976 | 4,967 | 9 | 8 GPS numeric-load failures and 1 GPS timestamp check failure |
| LRV4313 | 1,342 | 1,273 | 69 | Channel 8 shape or sample-count failure |
| **Total** | **6,318** | **6,240** | **78** | |

The audit covered 41,934 sensor and GPS files. It found zero byte-identical MAT waveform payloads shared across traversal keys among passing waveform members. That check does not cover near-duplicates or payloads re-encoded in another file. Of the 6,240 accepted traversals, 587 lie in Region 4, which has no publisher directional layout. Numeric eligibility therefore permits a broader waveform study. Maintenance training still needs validated targets and negative follow-up.

[Published aggregate](../../model_training/rail_care/evidence/dr_train_phase2_archive/numeric_qc_summary.json) · [Maintenance-label audit](DR_TRAIN_MAINTENANCE_VERIFICATION.md)
