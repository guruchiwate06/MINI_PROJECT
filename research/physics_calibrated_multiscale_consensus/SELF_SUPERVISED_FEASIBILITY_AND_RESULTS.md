# Self-Supervised Feasibility & Empirical Results (`Phase G`)

## 1. Decision Gate Before Training
Based on Phases B–F (`evidence/phase_ef_summary.json`):
- Among low-scoring training OOF peaks near documented sites (`s10 < 0.35`), **`197` passes (`62.3%`)** already exceed `1.25x` speed-detrended clean-channel MAD contrast (ranking/fusion bottleneck addressed by `F2_ms_plus_coincidence`), whereas **`119` (`37.7%`)** show weaker simple MAD contrast.
- Before finalizing PCMC without neural components, Phase G tests one strictly bounded **inductive self-supervised probe on the RTX 5070 Laptop GPU** to verify whether unlabeled representation learning adds orthogonal defect information beyond `ROBUST18`.

---

## 2. Inductive Unlabeled Pretraining Setup (`run_pcmc_phase_g_ssl.py`)
- **Zero-Leakage Scope:** Pretrained exclusively on outer-train run waveforms (`Folds 1, 2, 3`; `seed=42`); held-out test waveforms are **never opened**.
- **Clean-Channel Normalization:** Uses the 5 verified non-engine channels (`[Ch1, Ch3, Ch4, Ch5, Ch6]`, excluding `Ch2`), normalized per run by unlabeled median and MAD, clipped to `[-10, +10]`.
- **Architecture & Objective:** Compact 3-layer 1D Convolutional encoder-decoder (`16-dim` latent -> `32-dim` mean+std pooled embedding) trained for `25` epochs (`AdamW lr=2e-3`) on RTX 5070 CUDA to reconstruct masked `30 ms` contiguous waveform chunks.
- **Linear Probe:** Frozen embeddings are evaluated strictly via balanced `LogisticRegression(C=0.5)` on complementary inner folds (`OOF`, `195` opps) and outer `Val` (`9` opps), both alone (`ssl_linear_only`) and blended (`0.85 * rf18_ens9 + 0.15 * ssl`).

---

## 3. Empirical DEV Comparison (`evidence/phase_g_ssl_dev.csv`, `phase_g_summary.json`)

| Model (`Folds 1–3, seed=42` DEV) | Mean OOF Window AUC | Mean OOF Window AP | Mean Val Window AUC | `val_k1` Hits | `oof_k3` Hits |
|---|---:|---:|---:|---:|---:|
| **`rf18_ens9` (non-neural baseline)** | **0.9024** | 0.5540 | **0.9108** | **7 / 9** | **92 / 195** |
| `blend_85_ens9_15_ssl` | 0.8975 (-0.0049) | **0.5546** (+0.0006) | 0.9083 (-0.0025) | 7 / 9 | 91 / 195 (-1) |
| `ssl_linear_only` | 0.6505 | 0.2025 | 0.6098 | 3 / 9 | 53 / 195 |

- **GPU Compute Profile:** Ran natively on **NVIDIA GeForce RTX 5070 Laptop GPU** (`8151 MiB` total, `34.56 s` across all 3 folds).

---

## 4. Verdict: Reject SSL for Final PCMC
Despite running quickly and cleanly on the RTX 5070, unlabeled 1D convolutional masked reconstruction representations substantially underperform hand-crafted physical distribution and spectral features (`0.651` vs `0.902` OOF AUC) and **slightly degrade both validation AUC (`0.9108 -> 0.9083`) and OOF inspection hits (`92 -> 91/195`)** when blended with `rf18_ens9`. Consistent with verified railway dynamics (`Phase E`), localized defect amplitude/entropy contrast already captures the discriminative acoustic/vibration content available in these `13` training runs without risking neural overfitting on `4–5` unique training sites. **Phase G rejects SSL prior to test lock.**
