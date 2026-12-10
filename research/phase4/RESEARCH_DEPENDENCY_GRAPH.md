# Research dependencies

Source `research/rail-bench-phase3` at `4be03cf83b626b8adde3e40354f49c0e1fd1948c`. The retained comparison uses archived, scope-matched scores. It does not require retraining the historical deep models. See the [archived experiment protocol](../EXPERIMENT_PROTOCOLS.md), [spatial replay](../INSPECTION_BENCHMARK_RESULTS.md), [provenance audits](../LEAKAGE_AUDIT.md), and [Phase II registry](../phase2/EXPERIMENT_REGISTRY.csv).

```mermaid
flowchart TD
  V[Rail-VIVID repeated survey runs] --> M[Grouped splits and location shortcut audit]
  M --> B[RF, CNN, TCN and SSL-TCN score archives]
  M --> T[TRACK-OT++ alignment and robustness]
  T --> R[RAIL-CARE fusion and shuffled reliability controls]
  B --> P[Fixed workload and one-to-one site recovery]
  R --> P
  P --> S[Paired site, grid, suppression and exact selector sensitivities]
  P --> E[Prospective one-pass, three-referral benchmark]
  U[Licensed independent survey and sealed logger] --> E
  V --> C[Blinded marker packet]
  H[Two human annotations and attributable checkpoint] --> C
  C --> A[Controlled marker interventions]
  Q[Verified CITEF measurements] --> L[Paired 24–34 mm physical contrast]
  D[DR-Train archive recovery and numerical QC] --> X[Waveform duplicate and score shift audits]
  X --> Y[Independent targeted raw equality and partition audit]
  D --> W[Timing and geometry investigation]
  K[Verified clocks, track survey and alignment] --> Z[Physical wavelength transfer]
  W --> Z
  D --> J[Maintenance outcome evaluation]
  I[Executed work orders, measured track link and negative follow-up] --> J
```

The GPS shortcut work motivates withholding acquisition and spatial context and keeping the evaluation on shared support. TRACK-OT++ contributes mechanisms and stress tests, while the frozen primary result and missing original artifacts bound its claim. RAIL-CARE comparisons include nuisance controls and weight shuffles. CITEF measures a distinct physical response. DR-Train supports provenance and score stability. Prospective maintenance, physical transfer and independent point recovery have separate admission gates. [Phase II master report](../phase2/PHASE_II_MASTER_REPORT.md) · [Phase III release](../phase3/README.md)
