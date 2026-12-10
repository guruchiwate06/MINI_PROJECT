# Successful component inventory

| Method | Greedy primary hits | Score construction | Mechanism isolated |
| --- | ---: | --- | --- |
| Local RF + TCN | 42 | Historic validation-AP blend, per-cell mean and half raw plus half clipped local logit contrast | Adds local background adjustment to the same blend |
| Moving-average RF + TCN | 41 | Same blend and grid, symmetric mean within 10 m on the same support component | Adds smoothing to the same blend |
| Raw RF + TCN | 36 | RF and TCN probabilities with a validation-selected weight, then per-cell mean | Tests a blend with no spatial transformation |
| RF | 28 | Archived random forest of vibration statistics, then per-cell mean | Physics feature detector with no neural branch |
| RAIL-CARE | 28 | Bounded transport-quality weight interpolates between RF and TRACK-OT++ | Tests adaptive multimodal rescue |

The primary endpoint holds the grid, support, exclusion and site matcher fixed. Relative to the raw blend, local adjustment gains six hits and smoothing gains five. Exact selection ties both edits at 42. These measurements justify a controlled postprocessing ladder. They supply no standalone evidence for a new neural architecture.

The pinned physics cache contains 66 features across six channels. It supplies amplitude, distribution and frequency summaries, including RMS, peak-to-peak, crest factor, kurtosis, centroid and band-energy fractions. Spectral entropy, median absolute deviation and interquartile range are separate feature candidates. Energy fractions use the prepared sampling convention and native channels. The V2 physics RF uses fixed tree limits and a balanced bootstrap, with historical RF, robust scalar controls and balanced ridge-regularized logistic regression on the same cache.

[Spatial replay](../../model_training/rail_care/run_spatial_benchmark.py) · [Matched physics scorer](../../model_training/rail_care/run_physics_baselines.py) · [Feature extractor](../../model_training/src/features/extractor.py)
