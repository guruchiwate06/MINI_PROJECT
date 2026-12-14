# Beyond Average Precision in Onboard Railway Inspection

**Rajguru Chiwate, Sanket Deka, Shaunak Rane, Yash Pandit, and Pranav More**

School of AI & Future Technologies, Universal Ai University, Karjat, Maharashtra, India

rajguru.chiwate@universalai.in, sanket.deka@universalai.in, shaunak.rane@universalai.in, yash.pandit@universalai.in, pranav.more@universalai.in

## Abstract

Onboard railway detectors rank many overlapping signal windows, while field crews can visit only a limited number of locations. We replay this inspection decision on Rail-VIVID using joint traversal and spatial holdout, common route support and one-to-one matching of referrals to documented track features. At one traversal, three referrals and 5 m tolerance, locally adjusted Random Forest and temporal convolutional network scores recover 42 of 81 repeated site opportunities, compared with 36 for the unadjusted scores, 41 for a 10 m moving average and 10 for full TRACK-OT++. Exact selection ties local adjustment and smoothing at 42, and their greedy ordering splits evenly across ten grid origins. In a separate 25-arm replay, the window-average-precision leader ranks tenth by site recovery at the same workload. An independent CITEF component experiment corroborates a narrow wavelength response on two selected severe corrugation intervals. A separate DR-Train audit confirms 35 pairs with identical decoded vibration and GPS arrays despite distinct source hashes. Together, the results show how model rankings depend on the inspection decision and motivate disclosing geographic support, repeated units, localization tolerance and referral policy. The evidence supports a retrospective single-corridor benchmark and a protocol for blinded evaluation on independently surveyed corridors.

**Keywords** railway inspection, fixed inspection budget, one-to-one matching, vibration, spatial holdout, site recovery

## 1. Introduction

A vibration detector may assign several high scores to overlapping windows near one rail feature. Each window affects average precision (AP), while a crew referral covers one visit. Other highly scored windows may lie near a feature without localizing it closely enough for a field inspection. Operational evaluation therefore needs a spatial support definition, a workload limit and an outcome tied to physically distinct targets. We ask how model ordering changes when these criteria determine the historical Rail-VIVID replay.

Our contribution is a reproducible decision benchmark on documented joints and turnouts, a matched comparison of score and referral rules, and evidence showing where the replay ceases to support generalization. Candidate separation, discrete assignment and location-aware evaluation are established tools. The contribution is their joint application and audit in this railway setting. [Rail-VIVID](https://doi.org/10.1038/s41597-026-07555-y) · [Formal specification](../MATHEMATICAL_FORMULATION.md)

## 2. Related work and research gap

FROC uses localization when evaluating candidate marks. Event-based metrics use collars around reference events. Facility-location work formalized optimizing coverage with constrained resources. Onboard railway studies link measured vibration to rail or geometry conditions, including field axle-box investigations and selected corrugation intervals. These precedents motivate specifying the denominator, supported track, workload and tolerance together. We examine the empirical difference between window ranking and site recovery under a common field-referral constraint. [FROC](https://doi.org/10.1093/rpd/ncq017) · [Event metrics](https://doi.org/10.3390/app6060162) · [Maximal coverage](https://doi.org/10.1111/j.1435-5597.1974.tb00902.x) · [Axle-box sensing](https://doi.org/10.1007/978-3-032-04774-8_14) · [Corrugation method](https://doi.org/10.3390/math13172815)

## 3. Inspection decision

Define the feasible grid on the common scored route. Given a score rule and at most three referrals, select locations more than 20 m apart. The primary grid is spaced at 5 m. Match each selected location to at most one inventoried target within 5 m and each target to at most one selected location. Maximize matched cardinality and minimize total matched chainage error among equivalent matchings. Report recovered sites, referral slots filled, supported route, localization errors and the target denominator. We compare greedy rank-order selection, exact maximization of summed scores at feasible cardinality and a score-coverage surrogate. Each policy operates without target locations. [Benchmark methods](../../INSPECTION_BENCHMARK_PROTOCOL.md) · [Score selection](../../OPTIMIZATION_RESULTS.md)

## 4. Data, provenance and partitioning

Rail-VIVID records six vertical vibration channels and synchronized camera data from repeated traversals of one 1.4 km experimental corridor. The primary replay uses nine documented targets and folds that hold out inspection sectors and traversals. Shared test traversals recur across sectors and all tested scores share the historical source dataset. Validation selects the RF + TCN blend before the historical test evaluation. We use common archived prediction support and freeze referral rules for replay. Grid, tolerance, selector and retrospective model variants are reported as sensitivity analyses. The physical inventory comprises documented track features, while unlisted locations have limited interpretation in the absence of an exhaustive defect survey. Camera-visible temporary reference markers motivate separate shortcut controls. [Dataset descriptor](https://doi.org/10.1038/s41597-026-07555-y) · [Provenance](../../DATASET_PROVENANCE_REPORT.md) · [Leakage audit](../../LEAKAGE_AUDIT.md)

## 5. Baselines and results

| Frozen score rule | One pass, 5 m greedy | One pass, 5 m exact | Three passes, 10 m greedy |
| --- | ---: | ---: | ---: |
| RF | 28/81 | 28/81 | 14/27 |
| RF + TCN | 36/81 | 36/81 | 16/27 |
| RF + TCN, local adjustment | 42/81 | 42/81 | 22/27 |
| RF + TCN, 10 m moving average | 41/81 | 42/81 | 16/27 |
| Full TRACK-OT++ | 10/81 | 14/81 | 10/27 |
| RF + full TRACK-OT++, equal weights | 23/81 | 24/81 | 19/27 |
| RAIL-CARE | 28/81 | 29/81 | 17/27 |

Every row uses three referrals per list in this table. The one-pass evaluation gives 27 lists and the three-pass setting nine lists. A separate seed-matched comparison found axle RMS, logistic regression and RF each recovered 9/27 at the same one-pass workload. In a separate 25-arm fusion replay, the top window AP arm (0.4474) recovered 0.926 targets per list and was tenth by recovery, while the best recovery in that archive was 1.333. The Spearman association across matched arms was 0.694 for window AP and 0.908 for segment AP. Under three passes and 10 m, the equal RF + full TRACK-OT++ blend recovers 19/27, below 22/27 from local RF + TCN. [Optimization archive](../../OPTIMIZATION_RESULTS.md) · [Physics baselines](../../PHYSICS_AWARE_RESULTS.md) · [Rankings table](../generated/ap_recovery.csv)

The local-minus-smoothing difference changes from −5 to +6 matches under site deletion and turns into an exact-selector tie. Each wins at five of ten grid origins. Rebinning the 5 m grid to 10 m lowers local-adjustment greedy recovery to 28/81. RAIL-CARE's clean gate recovers 28/81, compared with a mean of 28.229 after 1,000 within-traversal weight shuffles. These controls found no demonstrated reliability-gate contribution under this replay. The actual marker masking experiment awaits verified original camera lineage and independent annotations. [Sensitivity](../ROBUSTNESS_AND_SENSITIVITY.md) · [Controls](../../STATISTICAL_ANALYSIS.md#clean-reliability-sensitivity-with-1000-draws) · [Camera audit](../CAMERA_SHORTCUT_VALIDATION.md)

## 6. Statistical limitations and operational implications

The headline 81 opportunities repeat nine sites on one corridor. Differences are paired descriptions of these sites, traversals and model fits. One corridor supplies no between-corridor variance estimate. Site recovery at a fixed workload and tolerance is relevant when a crew has limited time. Route access cost, travel time and repair value were unmeasured. Reporting window AP alongside recovery shows whether detector ranking carries over to the bounded decision. The moving average and simple vibration controls quantify how much evidence a more complex method would need to justify its use. [Statistical audit](../STATISTICAL_STRENGTHENING.md)

## 7. Independent evidence and discussion

In CITEF, published severe corrugation intervals were selected from one surveyed line. Across four traversals and two intervals the 24–34 mm band exceeded broadband target-to-flank ratios in all eight paired cells. These data support a physical component result for a particular response. The comparison flanks lack a complete defect inventory, so an independent fixed-workload field replay is still pending. [CITEF experiment](../../phase2/CITEF_WAVELENGTH_RESULTS.md)

The canonical DR-Train audit retained 6,240 numerically valid traversals. Independent readback verified 35 distinct-key pairs with identical five-channel acceleration and GPS arrays in byte-distinct files. Thirty-four pairs crossed published calendar-day identifiers. Randomly holding out about one fifth of key dates split an average of 11.22 pairs across train and test. The actual Phase III chronological boundary split zero pairs. The duplicate-controlled label-free cohort has 6,170 records. DR-Train still lacks independently verified waveform-to-chainage timing and prospectively adjudicated tracked maintenance outcomes for this study. The data do not yet support supervised transfer. [Archive audit](../DECODED_DUPLICATE_VERIFICATION.md) · [Timing audit](../SENSOR_TIMEBASE_AUDIT.md) · [Maintenance feasibility](../GROUND_TRUTH_ADMISSION_PROTOCOL.md)

## 8. Reproducibility

The repository includes published benchmark aggregates, split checks, per-site tables, scripts, a source manifest and separate frozen public audit outputs. The independent protocol commits score-only lists and a survey fingerprint before scoring. It fixes the target definitions, coverage, holdout and baseline rules before opening outcomes. Run the Phase IV public aggregate replay and synthetic scorer tests described in the supplement. Raw data remain with the original providers. [Phase IV release](../README.md) · [Technical supplement](TECHNICAL_SUPPLEMENT.md)

## 9. Conclusion

Referrals limited by distance and workload yield a different view of detector utility from window AP in the Rail-VIVID replay. The current evidence establishes that difference on one corridor and identifies circumstances where two simple spatial score rules are practically tied. A blinded, surveyed second corridor is the next empirical test of portability. Additional independent corridors are necessary for population-level inference.
