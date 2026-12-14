# RTX 5070 laptop preflight

The 9 December 2026 15:05 IST preflight reported an RTX 5070 Laptop GPU with 8,151 MiB total and 7,631 MiB free, driver 617.42 and driver-reported CUDA 13.4. The Core Ultra 9 275HX exposed 24 cores and 24 logical processors. Free RAM was 2.99 of 15.43 GiB. Free space was 150,515,380,224 bytes on C: and 386,731,474,944 bytes on E:.

The inspected dl_venv had Python 3.11.17, NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.1, scikit-learn 1.9.1 and h5py 3.14.0. This environment lacked PyTorch, as did the inspected Anaconda environment and empty rail_env. The preflight did not find nvcc. The bounded tests use one BLAS thread and run on CPU.

The raw Rail-VIVID directory had 20 sensor CSVs totaling 1,889,194,775 bytes and 105,901 JPEGs. Prepared tables report 20 runs, nine sites, 18,775 windows, 105,901 frame records, 18,775 feature rows and four split manifests. The prepared NumPy waveform directory was unavailable. The recheck found 94 conventional checkpoint/model files and zero TRACK-OT checkpoints.

The preflight measured DR-Train at 103,612,985,860 / 138,788,359,897 bytes and the initial CITEF file at 187,650,048 / 192,214,254. Separate scheduled continuations await the complete publisher hash checks.

[Latest external status](EXTERNAL_VALIDATION_RESULTS.md) · [Checkpoint coverage](PREDICTION_ARTIFACT_RECOVERY.md)
