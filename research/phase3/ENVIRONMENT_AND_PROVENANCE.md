# Environment and provenance

| Item | Verified value |
| --- | --- |
| Source branch | `research/rail-bench-phase2` |
| Phase II pinned commit | `b64f0de7080cd267a5e036ad8dd28330a365a0e1` |
| Canonical numeric QC commit | `9cbc34e33c7eb8af03b0ae02069fa602ec9e7719` |
| Waveform runner freeze | `d2acde3d17b4160d4b6ebe2fe6bd2d3e8487e7a7` |
| Publisher archive | 138,788,359,897 bytes, verified MD5 `4162d8050b97c3b0a9618676d87e2e6e` |
| Private publisher manifest SHA-256 | `d0eee890b4b88711bedbbf2f51b15ea57551fe5ba0b019a85aabe706f83b176a` |
| Phase II private QC checkpoint sequence digest | `475c63a7215a1e76ff750d510fe5a072e627d793fbcd0ca85fc287ece3bb1b60` |
| Phase II numeric summary SHA-256 | `762210d136188707d67778869884bbf8b59fdc8fb21aac9899312d11ba44c6bb` |
| Laptop GPU | NVIDIA GeForce RTX 5070 Laptop GPU, driver 617.71, 8,151 MiB VRAM |
| Python environment | Python 3.11.17, NumPy 2.4.6, SciPy 1.17.1, h5py 3.14.0, pandas 3.1.1, scikit-learn 1.9.1, statsmodels 0.15.0, TensorFlow 2.21.0, Keras 3.15.1, Matplotlib 3.11.2, joblib 1.6.0 |
| PyTorch and CUDA | PyTorch absent in `dl_venv`. NVIDIA reports CUDA UMD 13.4. Feature extraction and ranking use CPU with one BLAS/OMP thread. |
| Scratch available at preflight | 196,943,020,032 bytes on E: (exFAT) and 149,354,500,096 bytes on C: (NTFS) |

The laptop checked the read-only rebuilt archive's size and modification time against the Phase II checkpoint context. The publisher MD5 comes from the persisted archive readback. The runner parses the ZIP directory and verifies consumed payloads with Phase II SHA-256 and ZIP CRC. It reconciles complete identity sets and recomputes published QC counts from all 64 private batches. The preflight found zero active research or download processes. Six prior research scheduled tasks were disabled. Phase III uses a separate worktree.

Feature checkpoints and publisher member rows stay outside the worktree. The pilot wrote 16.5 MB including the roughly 15 MB cohort manifest. Projected aggregate private output was roughly 0.3 GB. The extraction reserves 2 GiB of scratch space.

The first four steady batches took 25.5 s per 40 traversals. A point sample measured 257 MiB worker RAM and 0% GPU utilization at 200 processed. Three later two-second E: read-throughput samples ranged from 34.6 to 45.4 MiB/s. The logical disk busy-time counter returned values over 100, so the usable measurement is the throughput rather than a physical fraction of busy time.

The full extraction took 115.60 min, including 82.78 min of CPU time, and wrote 266.2 MB of private output. The label-free evaluator took about 16.7 s based on logged file timestamps. The cached duplicate audit took 11.85 s. The laptop published the aggregate evidence and disabled the completed run's publication task.

[Zenodo release](https://zenodo.org/records/5816232) · [Archive recovery evidence](../../model_training/rail_care/evidence/dr_train_phase2_archive/) · [Pilot data](evidence/waveform_pilot.json)
