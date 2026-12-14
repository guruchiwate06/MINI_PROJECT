# Waveform feature results

The frozen pilot selected one middle-date traversal per vehicle, region and recorded direction. It completed **32/32 traversals and 208/208 accelerometer waveforms**, including both vehicles and all eight regions. Sixteen traversals passed the GPS route screen, 12 had inadequate trajectory support and four were in Region 4 with no directional layouts. It found zero decoded exact duplicates and zero normalized-prefix matches in the pilot. Sixteen passes per vehicle provide a smoke check, with limited inference about the full archive. [Pilot aggregate](evidence/waveform_pilot.json)

| Pilot quantity | Measurement |
| --- | ---: |
| Overall wall time | 49.49 s |
| CPU time | 36.41 s |
| Payload read, SHA-256 and decode | 13.54 s |
| Feature computation | 29.53 s |
| Member bytes, compressed | 963,857,275 |
| Member bytes, uncompressed | 1,143,962,314 |
| Private checkpoint and cohort output | 16,480,354 bytes |
| Mode | CPU, one BLAS/OMP thread |

## Time base and physical interpretation

Front cabinet median waveform-samples/GPS-duration ratios were 1,651.618 for LRV4306 and 2,048.002 for LRV4313. Pilot 5th–95th percentiles were 1,651.613–1,651.622 and 2,048.001–2,048.011. The descriptor lists a nominal 1.6 kHz acquisition rate. These observed ratios are empirical checks on the time bases, pending publisher confirmation and access to clock anchors. The published example MATLAB code uses conflicting acceleration-unit labels. Amplitudes remain in native units. Cross-vehicle amplitude ratios require calibration. [Publisher methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC6690915/) · [Feature protocol](WAVEFORM_FEATURE_PROTOCOL.md)

![Pilot sample-count-to-GPS-duration ratios](generated/pilot_sample_count_to_gps_duration.png)

A spatial wavelength produces a temporal frequency of speed divided by wavelength in a constant-speed segment. At 10 m/s the 24–34 mm candidate band occupies roughly 294–417 Hz. At 20 m/s it occupies roughly 588–833 Hz. The shortest wavelength can exceed the nominal 800 Hz Nyquist limit at the higher speed. These are sampling bounds, separate from whether the signal contains that wavelength. DR-Train's pass-level speed proxy cannot establish segment-level speed or register a vibration window in chainage. The study therefore has zero qualifying waveform-to-track or synchronized interchannel exposures for spatial spectra, coherence or physical 24–34 mm transfer.

[Phase II CITEF comparison](../phase2/CITEF_WAVELENGTH_RESULTS.md)

## Full-cohort extraction

The RTX 5070 processed **6,240/6,240 traversals and 35,019/35,019 acceleration streams** in 156 batches. The 4,967 LRV4306 traversals each contribute five channels. The 1,273 LRV4313 traversals each contribute eight. Feature extraction included all 587 numerically valid Region 4 traversals.

| Full-run quantity | Measurement |
| --- | ---: |
| Wall time | 6,936.29 s (115.60 min) |
| CPU time | 4,966.63 s (82.78 min) |
| Payload read, SHA-256 and decode | 2,646.97 s |
| Signal feature computation | 4,198.75 s |
| Consumed ZIP member bytes | 120,041,789,271 compressed, 161,208,257,642 decoded member bytes |
| Private output | 266,161,231 bytes, including the private cohort manifest |
| GPS screening | 2,828 route-supported, 2,825 insufficient route support, 587 without directional layouts |

The 2,828 route-supported trajectories supply GPS-based matching and pass-level speed proxies. The number of independently registered waveform-to-track traversals remains zero. The front cabinet medians of waveform samples per GPS second were 1,651.617 for LRV4306 (5th–95th percentile 1,651.535–1,651.629) and 2,048.004 for LRV4313 (2,048.001–2,048.012). These differences establish a time-base discrepancy with the descriptor's nominal 1,600 Hz. Recover the actual acquisition clock and calibration before harmonizing amplitudes or assigning physical wavelengths.

![Full-cohort sample-count-to-GPS-duration ratios](generated/sample_count_to_gps_duration.png)

[Full waveform aggregate](evidence/waveform_full.json) · [Eligibility counts](generated/eligibility.csv) · [Environment and resource measurements](ENVIRONMENT_AND_PROVENANCE.md)
