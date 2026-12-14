# DR-Train waveform feature protocol

The extraction cohort is the intersection of publisher membership eligibility and per-member numeric QC. The Phase II protocol and archive can be reproduced through the fingerprints in [the upstream evidence](../../model_training/rail_care/evidence/dr_train_phase2_archive/). The runner reads the rebuilt archive on the RTX 5070 and verifies the private membership hash, saved archive size and modification time, QC manifest reconciliation and all decoded member payload hashes. It writes the private manifest and 40-traversal checkpoints outside Git.

## Waveform support

Use whole recorded vectors. Preserve vehicle and mount. Report amplitude in native units. Publisher text nominally describes 1.6 kHz. The preflight observed incompatible sample-count-to-GPS-duration ratios between vehicles and conflicting acceleration units in publisher MATLAB code. Frequency is therefore reported in cycles per original sample. Archive metadata ratios are retained as diagnostics rather than calibration. The PSD uses overlapped Hann windows and bands with edges [0.003125, 0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.5] cycles per sample. Each band integrates the density over non-overlapping Fourier bins. Native and median-centered RMS, robust percentiles, MAD, crest and impulse factors, skewness, excess kurtosis and 16-sample autocorrelation are computed separately for each sensor. Constant signals have undefined normalized shape metrics. The two cabinet channels also get half-size Welch windows, filtered 2:1 decimation and deterministic additive Gaussian noise at 10% of native standard deviation.

## GPS and physical limits

Screen each trajectory against the matching publisher layout using directional northing progression, maximum 15 m nearest surveyed point, at least 90% near-route fixes, at least 20 fixes, monotonic GPS time with no gaps over three seconds, net progress at least 200 m and limited path backtracking. GPS-based chainage advance over elapsed time provides a traversal-level speed proxy. Time/position support remains subject to receiver error, route overlap and undocumented survey revision dates. Region 4 has no published directional layout.

Archive sample vectors lack an independently validated clock anchor. Whole-pass route support permits matched comparisons of traversal summaries and a speed proxy. Window-level position, physical wavelength (including CITEF's 24–34 mm candidate band), and synchronized coherence require independently verified registration and usable acquisition rates. Native sample-count equality alone cannot establish synchronization. No defect interpretation is assigned to peaks or amplitudes.

[Dataset descriptor](https://pmc.ncbi.nlm.nih.gov/articles/PMC6690915/) · [Canonical Zenodo release](https://zenodo.org/records/5816232)
