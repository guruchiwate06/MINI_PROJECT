# PCMC Compute & Resource Telemetry Profile (`Phase N`)

## 1. Execution Platform
- **CPU:** `24` logical cores (`os.cpu_count() == 24`), `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` inside worker processes to prevent BLAS thread oversubscription.
- **GPU:** `NVIDIA GeForce RTX 5070 Laptop GPU` (`8151 MiB` total VRAM, CUDA active).
- **Environments:** `track_ot_v2_venv` (PyTorch CUDA + scikit-learn + SciPy + NumPy + pandas) and `dl_venv` (Matplotlib `200 DPI` figure generation).

---

## 2. Measured Wall-Clock Timings by Campaign Stage (Verified JSON Logs)

| Stage / Script | Execution Mode | Measured Wall Time (s) | Hardware Telemetry Notes | Source File |
|---|---|---:|---|---|
| **Phase A** (`run_pcmc_phase_a.py`) | Single-process (`20` waveform SHA-256 + full grid & peak checks) | `109.24 s` | RTX 5070 idle (`298 MiB`, `35 C`) | `configs/pcmc_reference_freeze.json` |
| **Phase B** (`run_pcmc_phase_b_registration.py`) | Single-process (`20` raw CSVs + `960` 6-ch FFT cross-corr lags + DEV shifts) | `69.58 s` | Full 2 kHz CSV timestamp + GPS cadence scan | `evidence/phase_b_summary.json` |
| **Phase C** (`run_pcmc_phase_c_stability.py`) | **24-core `ProcessPoolExecutor`** (`9` slot workers × `n_jobs=2` + `20` eval workers) | `219.23 s` | Replaces single-core run (previously `>432 s` incomplete); `1,900+` RF/ET fits | `evidence/phase_c_summary.json` |
| **Phase D** (`run_pcmc_phase_d_multiscale.py`) | **8-way `ProcessPoolExecutor`** (`5` scale maps × `4` pools × `2` sources + exact oracle) | `83.89 s` | Zero-leakage 3-tier oracle & correspondence | `evidence/phase_d_summary.json` |
| **Phases E–F** (`run_pcmc_phase_ef_physics.py`) | **18-core `ProcessPoolExecutor`** (`2 kHz` Welch PSD + `18` slot/pool jobs) | `16.42 s` | Near-linear scaling across 18 workers | `evidence/phase_ef_summary.json` |
| **Phase G** (`run_pcmc_phase_g_ssl.py`) | **RTX 5070 CUDA** (`25` epochs masked Conv1D AE × `3` folds + linear probe) | `34.55 s` | `1033 MiB / 8151 MiB` VRAM, `40 C` | `evidence/phase_g_summary.json` |
| **Phase J** (`run_pcmc_phase_jk_replay.py --part dev`) | **Multi-core `ProcessPoolExecutor`** (`11` arms × `9` fold-seeds DEV) | `116.90 s` | Locked `pcmc_frozen_model.json` | `configs/pcmc_frozen_model.json` |
| **Phase K** (`run_pcmc_phase_jk_replay.py --part test`) | **Multi-core `ProcessPoolExecutor`** (`11` arms + perturbations + test oracles) | `179.93 s` | `test_exposure_count = 1`; `298 MiB` VRAM | `evidence/phase_k_replay_telemetry.json` |

---

## 3. Operational Inference Cost & Efficiency Conclusion
- End-to-end continuous 5-scale mapping + support scaffolding + centroid extraction + annulus physics computation requires `~2.97–3.03 s` per test run (`ms_per_run` in `evidence/frozen_pcmc_replay.csv`), whereas inference of `perm5` (`5 × 128 = 640` shallow `max_depth=12` trees) or `ens9` (`1152` trees) runs in milliseconds on CPU with **zero GPU dependency**.
- Rejecting the Conv1D SSL probe (`Phase G`) keeps deployment lightweight, CPU-native, deterministic, and completely free of neural checkpoint distribution overhead.
