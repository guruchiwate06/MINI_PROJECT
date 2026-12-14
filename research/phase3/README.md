# Rail-VIVID Phase III

The RTX 5070 completed 6,240 traversals and 35,019 acceleration streams. The label-free benchmark evaluated 6,170 traversals after decoded duplicate screening. Prospective maintenance forecasting remains at the data gate with zero verified, track-linked completion events and zero verified negative windows.

The [cohort audit](COHORT_CONSTRUCTION.md) and [environment](ENVIRONMENT_AND_PROVENANCE.md) trace the independent DR-Train data to Phase II and the publisher records. The [feature protocol](WAVEFORM_FEATURE_PROTOCOL.md) and [pilot results](PHYSICAL_FEATURE_RESULTS.md) document its waveform coverage and physical limits. The [label-free protocol](LABEL_FREE_BENCHMARK.md) evaluates perturbation and distribution shift under group-held-out splits. The [maintenance feasibility audit](MAINTENANCE_LABEL_FEASIBILITY.md) and [conditional protocol](SUPERVISED_BENCHMARK_PROTOCOL.md) carry the observed-outcome gate. The [publication assessment](PUBLICATION_STRENGTHENING.md) gives manuscript revisions for author review.

## Reproduction

From the repository root, use the established RTX 5070 Python environment during archive operations. The private cohort, checkpoint files and raw payloads are excluded from publication.

```powershell
$sourceDir = 'E:/DR_Train_Canonical/recovery_20261209'
$phase3Run = 'E:/DR_Train_Canonical/phase3'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

python -m unittest discover -s model_training/rail_care -p 'test_phase3*.py' -v

$sourceArgs = @(
  '--archive', "$sourceDir/data_files.rebuilt.zip",
  '--manifest', "$sourceDir/publisher_pass_manifest.jsonl",
  '--qc-private', "$sourceDir/canonical_numeric_qc/private"
)
python model_training/rail_care/run_phase3_beechview_coverage.py @sourceArgs --output "$phase3Run/beechview_coverage.json"
python model_training/rail_care/run_phase3_schedule_register.py @sourceArgs --private-output "$phase3Run/schedule_records.private.json" --output "$phase3Run/schedule_register.json"
python model_training/rail_care/run_phase3_waveforms.py @sourceArgs --mode pilot --output "$phase3Run/pilot"
# Inspect the pilot aggregate, resource and identity checks before the full run.
python model_training/rail_care/run_phase3_waveforms.py @sourceArgs --mode full --output "$phase3Run/full"
python model_training/rail_care/run_phase3_label_free.py --features "$phase3Run/full" --output "$phase3Run/label_free.json"
python model_training/rail_care/run_phase3_duplicate_audit.py --features "$phase3Run/full" --output "$phase3Run/duplicate_audit.json"
python research/phase3/summarize_phase3.py --require-full
```

To reproduce the public tables and figures, run the last command against the committed aggregate JSONs. The verifier reconciles counts with the Phase II evidence and checks split denominators and score ranges using public records. Run it without `--require-full` to produce the pilot diagnostic independently. See [Zenodo](https://zenodo.org/records/5816232) for the original publisher archive under CC BY 4.0.
