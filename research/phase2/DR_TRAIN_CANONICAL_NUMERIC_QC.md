# DR-Train canonical waveform quality-control protocol

Start from the byte-verified repaired archive and the private publisher membership manifest pinned in the previously released eligibility report. Include all 6,318 unambiguous canonical traversals. Keep the remaining 555 structural failures visible in the eligibility report. Validate each expected acceleration channel and one GPS member. Archive reads verify per-member ZIP CRC. The MAT criteria match the earlier study: numeric finite acceleration shaped as a vector with at least 256 samples and GPS with at least two observations, valid coordinate bounds and ordered timestamps with positive duration. Neither a numeric pass nor a metadata match establishes sensor calibration or the condition of the track.

Each 100-traversal checkpoint records private per-pass outcomes and sensor-file content hashes. It is safe to resume against the same archive, input manifest, runner and dependency versions. The aggregate release records vehicle, region and channel counts and cross-traversal exact waveform reuse. Review repeat digests and independent acquisition groups before final training splits. Do not publish the private member rows or raw archive data.

```powershell
python model_training/rail_care/run_dr_train_canonical_numeric_qc.py --archive <verified-rebuilt.zip> --manifest <publisher-pass-manifest.jsonl> --output <private-run-directory>
```

This protocol precedes the full cohort results. The prior figure of 1,334 passes came from the smaller reconstructed local cohort. The canonical membership result is separate.

[Verified archive and membership](../../model_training/rail_care/evidence/dr_train_phase2_archive/) · [Canonical QC implementation](../../model_training/rail_care/run_dr_train_canonical_numeric_qc.py) · [Label eligibility](DR_TRAIN_LABEL_PROTOCOL.md)
