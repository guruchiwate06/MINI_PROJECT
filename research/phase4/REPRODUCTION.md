# Phase IV provenance and reproduction

The worktree started at `4be03cf83b626b8adde3e40354f49c0e1fd1948c` on `research/rail-bench-phase3`. The Phase II source lineage is `b64f0de7080cd267a5e036ad8dd28330a365a0e1`. Phase IV is published independently on `research/rail-bench-phase4`. The historical five-page PDF and DOCX were retained verbatim.

## Public verification

Run the following on an isolated environment with Python 3.11, NumPy, SciPy, pandas, scikit-learn, h5py and Matplotlib. The CI workflow records exact package versions and validates the legacy release, Phase II and Phase III evidence, Phase IV synthetic fixtures and frozen aggregate replay.

```text
python model_training/rail_care/check_benchmark_release.py
python model_training/rail_care/audit_published_evidence.py
python research/phase2/summarize_evidence.py
python research/phase3/summarize_phase3.py --require-full --output <scratch-directory>
python -m unittest discover -s model_training/rail_care -p "test_phase2*.py" -v
python -m unittest discover -s model_training/rail_care -p "test_phase3*.py" -v
python -m unittest discover -s model_training/rail_care -p "test_phase4*.py" -v
python research/phase4/replay_statistics.py --check
```

The optional figure build reads published Phase III/IV aggregates and writes two PNG files. `python research/phase4/replay_statistics.py --figures`. Rebuild times are hardware-dependent. Test pins in source are intentional and keep the raw scripts bound to the authenticated archive and exact candidate cohort.

## Private RTX 5070 readback

Use the verified DR-Train archive (MD5 `4162d8050b97c3b0a9618676d87e2e6e`), candidate manifest and Phase III QC member hashes. The published Phase III feature digest is `8e0cb24d19fd3bf93d21c086f59318515f0cde215188dd8d93fc6ca4d93adc6a` and manifest SHA-256 is `d0eee890b4b88711bedbbf2f51b15ea57551fe5ba0b019a85aabe706f83b176a`. The Phase III checkpoint set carries the resumable upstream feature extraction. Phase IV readback is short and restarts per command. Use an isolated per-run output path.

```text
python model_training/rail_care/run_phase4_duplicate_verify.py --archive <zip> --manifest <manifest> --qc-private <qc> --features <features> --output <verification.json>
python model_training/rail_care/run_phase4_duplicate_leakage.py --features <features> --output <leakage.json>
python model_training/rail_care/run_phase4_recorded_dates.py --archive <zip> --manifest <manifest> --qc-private <qc> --features <features> --output <dates.json>
```

Preflight on the RTX 5070 recorded 158.23 GB free on C: and 196.25 GB on E:. Another unrelated Python process was left in place. One thread each was configured for OMP/OpenBLAS/MKL. No large transfers or GPU training jobs were launched. Timed independent readback was 32.35 s (8.55 CPU s), split and score replay 2.86 s and GPS-only read 12.49 s. Python 3.11.17, NumPy 2.4.6, SciPy 1.17.1 and h5py 3.14.0 are recorded with the duplicate output. Only derived aggregate JSON and figures are published. Retain raw waveform arrays, record IDs, dates and camera materials on the execution host.
