# Label-free waveform benchmarking protocol

Use the front and rear single-axis cabinet channels common to the two vehicles. Take native median-centered RMS on a log scale and square roots of relative band powers below 0.2 cycles/sample. Only records with both channels and finite shared support for the four perturbation comparisons enter the common benchmark. Keep all numerically valid records in the extraction cohort. Quarantine participants in decoded-payload matches and the matched-length normalized-prefix similarity shortlist from benchmarking, including same-day matches. Hold out complete collection dates. Dates are a conservative blocker for correlated acquisitions and paired vehicles.

For a vehicle-specific time test, fit before the last fifth of recording dates with a seven-day purge. The region test reserves region 5 on held-out dates using screened GPS support. Cross-vehicle tests fit on the earlier dates of the overlapping observation period and test on the later dates of the other vehicle. Report native amplitude transfer as an uncalibrated sensitivity and use the digital spectral-only comparison to remove potential unit differences. The different acquisition rates still affect spectral transfer. Restrict the matched vehicle comparison to identical day, region and layout direction, 250 m GPS-chainage endpoint bins and 2 m/s speed-proxy bins. Compare relative band shares within matched cells. Whole-pass support is a route-level screening proxy.

Each training fit sets its own median and IQR. Compare absolute robust amplitude/spectrum deviation, Isolation Forest with 128 trees, robustly standardized winsorized shrinkage Mahalanobis distance and 90%-variance PCA reconstruction error on the same test rows. Report test rank agreement, training-reference percentile drift, and a fractional top-decile overlap that handles score ties. Speed strata use fixed boundaries of 1, 6, 10, 14 and 24 m/s. For time and route tests, score half-size Welch windows and filtered 2:1 resampling as spectral-feature perturbations while retaining native record RMS. Omit these two comparisons for the amplitude-only baseline, whose input is identical by design. The 10% Gaussian jitter and fit-median rear-channel imputation affect both feature types. Fit each model once per split. Date-block and calendar-week-block percentile intervals use 299 replicates and require eight blocks. Whole-week sensitivity keeps nearby observations together. The intervals are conditional on the fitted model and observed groups.

Compare within-day distances between distinct published sequence-pair acquisitions with between-day distances for adjacent recorded dates matched on vehicle and route support within calendar months. Report month-block intervals where there are at least eight months. No labels are used in ranking, model selection or perturbation testing. Vehicle and route holdouts jointly shift calendar support. None of these experiments estimates defect recognition, track-level causal repeatability, or calibration to risk.

## Full-cohort results

The benchmark used **6,170 traversals** after excluding all 70 implicated in exact decoded duplicates or prefix-similarity matches. All 6,170 had common cabinet feature support. The vehicle-specific date tests used 956 LRV4306 traversals on 11 dates and 296 LRV4313 traversals on four dates. The Region 5 and time holdout used 91 LRV4306 traversals over 10 dates and 49 LRV4313 traversals on four dates. The reserve and seven-day purge apply before any score fitting.

### Ranking sensitivity

Shorter PSD windows and filtered resampling retained high rank agreement across the two vehicle-specific time tests wherever estimable. The 10% jitter condition also showed high agreement. These transformations leave the underlying operating conditions intact. Removing the rear cabinet had a substantially larger effect.

| Method | LRV4306 missing-rear Spearman ρ (95% date-block CI) | LRV4306 top-decile overlap | LRV4313 Spearman ρ | LRV4313 top-decile overlap |
| --- | ---: | ---: | ---: | ---: |
| Robust amplitude | 0.935 (0.923–0.949) | 93.8% | 0.970 | 90.0% |
| Isolation forest | 0.892 (0.867–0.909) | 76.0% | 0.933 | 73.3% |
| Shrinkage Mahalanobis | 0.844 (0.796–0.869) | 65.6% | 0.867 | 80.0% |
| Robust spectral | 0.786 (0.742–0.830) | 64.6% | 0.953 | 86.7% |
| PCA reconstruction | 0.407 (0.237–0.528) | 32.3% | 0.869 | 80.0% |

LRV4306's 11 test days fall in different weeks, so date and week intervals coincide there. LRV4313 has four dates and is below the eight-block threshold. The largest missing-channel agreement went to the robust amplitude score on both time holdouts. This score uses native amplitude from both cabinet channels and preserves the front channel when imputing the rear. The comparisons estimate sensitivity on the observed support. No defect labels were used.

![Ranking agreement across four perturbations](generated/ranking_stability.png)

### Matched characterization, repeatability, and transfer

- **Matched vehicles.** The two vehicles had 95 common day/route/chainage/speed cells across nine dates. The front-cabinet lowest included digital band had a median 0.482 larger share for LRV4313 under the defined normalization (95% date-block interval 0.221–0.544). The time-base and sensor-response differences preclude a physical band-energy attribution.
- **Repeated measurements.** In 222 matched LRV4306 within-month cells across 14 months, the median paired difference in log-RMS distance (between-day minus within-day) was −0.029 (95% month-block interval −0.056 to −0.003). The between-day comparison uses daily medians, which can reduce spread. The result does not imply that a sensor or a particular rail section changes less over longer periods. LRV4313 had 50 cells across six months and no reported interval.
- **Vehicle and time shift.** On both cross-vehicle/time holdouts (135 and 229 test passes), 100% of scores exceeded the training 95th percentile for Isolation Forest, PCA and shrinkage Mahalanobis, even in the spectral-only fit. The simple spectral baseline ranged from 0% to 100% exceedance across the two directions. With four to five test dates and two differently instrumented vehicles, these values describe a large score-distribution shift under this protocol. They cannot distinguish vehicle, calendar, operating condition or instrumentation effects.
- **Speed.** In the screened 1–6, 6–10 and 10–14 m/s strata of the date-held-out set, the LRV4306 robust spectral median training percentile rose from 0.618 to 0.782. LRV4313's fell from 0.690 to 0.465. This stratification uses the GPS pass-level speed proxy, and the strata can differ by route, equipment and operating conditions.

[Complete ranking and support aggregate](evidence/label_free.json) · [Perturbation table with date and week intervals](generated/ranking_stability.csv)
