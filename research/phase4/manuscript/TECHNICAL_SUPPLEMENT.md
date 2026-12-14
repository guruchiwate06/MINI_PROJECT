# Technical supplement to Beyond Average Precision in Onboard Railway Inspection

## S1. Rail-VIVID provenance and reference coverage

Twenty retained repeated traversals cover one 1.4 km corridor, with seven documented joints and two turnouts in the primary test support. Six acceleration channels are sampled at 2 kHz. Timestamped video and interpolated GNSS are linked in the publisher release. The audit identifies coverage masks, blocked geographic and traversal splits, and possible image shortcuts from cones. Test traversals recur across spatial sectors. Target speed is a nominal experimental condition. [Provenance](../../DATASET_PROVENANCE_REPORT.md) · [Leakage analysis](../../LEAKAGE_AUDIT.md)

## S2. TRACK-OT++ and RAIL-CARE controls

TRACK-OT++ aligns multimodal windows with a constrained transport mechanism, physical correspondence and drift/lag terms, then learns a cross-run representation and score. Removing components in the original factorial study probes those design choices. Aggregates and frozen cases support limited condition-specific comparisons. The model's primary one-pass recovery is 10 of 81. Its equal RF fusion has 19 of 27 at three passes and 10 m, compared with 22 from local RF + TCN. The 49/81 prediction-bundle audit and missing original camera weights and preprocessing limit what can be independently rerun. [Historical experiment registry](../../HISTORICAL_EXPERIMENT_REGISTRY.csv) · [Architecture source](../../../model_training/track_ot/model.py) · [Archive audit](../../phase2/PREDICTION_ARTIFACT_RECOVERY.md)

RAIL-CARE combines scored sensors via a reliability gate. Clean recovery is 28/81, compared with 29 for the frozen mean-weight control and 28.229 for 1,000 within-traversal clean permutations. Its methods retained the same physical support. Those controls did not establish an advantage for adaptivity. Gate sensitivity alone cannot attribute camera scores to particular image content. [Controls](../../STATISTICAL_ANALYSIS.md) · [Reviewer procedure](../CAMERA_REVIEWER_INSTRUCTIONS.md)

## S3. Inspection workload and selection

The primary calculation uses one traversal, three referrals, 5 m grid, strict separation above 20 m and 5 m inclusive chainage matching. The 81 opportunities repeat nine sites. Local adjustment recovers 42, smoothing 41, base RF + TCN 36 and RF 28. Exact summed-score selection gives 42 for both local adjustment and smoothing. Independently computed matching checks cardinality and minimum localization error. Admissible geometry, model lineage and support are part of the comparison. Conditional synthetic intervention and exact/coverage tests verify algorithms under controlled inputs. They are separate from field evidence. [Workload protocol](../../INSPECTION_BENCHMARK_PROTOCOL.md) · [Selector evidence](../../OPTIMIZATION_RESULTS.md) · [Synthetic coverage](../../phase2/SIMULATION_VALIDATION_REPORT.md) · [Public paired table](../generated/paired_sites.csv)

## S4. CITEF physical validation

CITEF released four aligned measurements from a separate line at nominal 40, 50, 60 and 75 km/h. They cover two preselected severe corrugation intervals. The preregistered 24–34 mm comparison exceeded broadband RMS contrast in all eight paired interval/pass cells, with target-to-flank ratios of 1.119–4.966. The 40–60 mm control exceeded 1 in one of eight. Selection based on noticeable conditions and unknown flank labels preclude estimating detection accuracy or corridor-level repeatability. [Physical protocol](../../phase2/CITEF_WAVELENGTH_PROTOCOL.md) · [Results](../../phase2/CITEF_WAVELENGTH_RESULTS.md)

## S5. Canonical DR-Train, duplication and timing

The pinned archive had 6,873 candidate keys, of which 6,318 met structural eligibility and 6,240 met numeric QC. GPS supports route grouping on 2,828. Zero traversals meet calibrated waveform-to-chainage registration. Duplicate controls reduced label-free support to 6,170. Independent readback confirmed 35 distinct-key pairs with equal raw decoded five-channel signals and GPS. Native dtype checks and member hashes constrain numerical conversion artifacts. Neither key date fits its shared decoded GPS span for these pairs. The true acquisition date and reason remain unresolved. The earlier short-prefix screen is a bounded sensitivity. [Cohort](../../phase3/COHORT_CONSTRUCTION.md) · [Numeric QC](../../phase2/DR_TRAIN_CANONICAL_NUMERIC_QC.md) · [Duplicate audit](../DECODED_DUPLICATE_VERIFICATION.md)

![DR-Train cohort](../figures/dr_train_cohort.png)

Randomized traversal, date and acquisition-group repartitioning exposes roughly 11 known pairs per draw on average. The actual chronological boundary split zero and retaining duplicate training records mainly altered isolation forest rankings under a common clean test set. Timing ratios (1,651.617 and 2,048.004 samples per GPS second) are incompatible with assuming common matched recording lengths at 1,600 Hz. Actual clocks, scale, offsets, speed and spatial registration remain open. [Partition study](../DUPLICATE_LEAKAGE_ANALYSIS.md) · [Calibration](../CALIBRATION_EVIDENCE.md)

## S6. Label-free perturbations and vehicle shift

For LRV4306, rear-channel omission reduced rank stability from 0.935 for robust amplitude to 0.407 for PCA; corresponding top-decile overlaps are 93.8% and 32.3%. The LRV4313 test had only four dates. Across 95 matched vehicle cells on nine dates, the lowest included digital frequency band had median share 0.482 higher for LRV4313. Its date-block interval was 0.221–0.544. Sensor response and timebase remain confounded. The reference lacks defect or maintenance labels. [Protocol and full results](../../phase3/LABEL_FREE_BENCHMARK.md)

## S7. Maintenance and conditional external evaluation

The Denise–Glenbury study narrows the records search to approximately 500 m in Region 5 and four scoped windows. Its reported assignments provide no audited join to our prospective 30-day executed-work and negative follow-up endpoint. No verified positives or negatives cleared Phase IV admission. The prepared custodian requests seek execution, spatial and date validity, continuous follow-up, exact traversal identifiers and reuse terms. [Maintenance source](../MAINTENANCE_SOURCE_DISCOVERY.md) · [Data requests](../DATA_ACCESS_REQUESTS.md)

CITEF, OnboardEU and other candidates supply physical or geometry components. No candidate cleared all independent fixed-workload gates. Once a new survey is available, hold out entire corridors, seal the outcome digest and score-only lists, then score one nominated pass with a three-visit constraint on common surveyed support. Register simple physical, RF, RF + TCN and the two spatial controls on development only. [External protocol](../INDEPENDENT_BENCHMARK_PROTOCOL.md) · [Candidate matrix](../DATASET_ADMISSION_MATRIX.csv)

## S8. Reproduction

Run from the repository root with Python, NumPy, SciPy, scikit-learn, h5py and Matplotlib. The public replay needs no dataset.

```text
python model_training/rail_care/check_benchmark_release.py
python model_training/rail_care/audit_published_evidence.py
python -m unittest discover -s model_training/rail_care -p "test_phase4*.py" -v
python research/phase4/replay_statistics.py --check
python research/phase4/replay_statistics.py --figures
```

The raw-data replay uses the pinned DR-Train inputs on the RTX 5070. See the [execution notes](../REPRODUCTION.md) and [claims register](../CLAIM_EVIDENCE_MATRIX.md).
