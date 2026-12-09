# DR-Train maintenance prioritization protocol

Define the target as the first qualifying corrective maintenance episode in an as-of section and rail within a fixed future horizon. Use 30 days as a development proposal and freeze the horizon with the operator before a clean comparison. Distinguish track section, rail side, metres, report date and execution date. Quarantine ambiguous positions and dates, inspection-only work and interventions outside the declared target definition. Collapse related work orders into episodes with published rules.

Validate date-effective work-to-section linkage against the historical reference track and complete-enough follow-up for negative examples. Treat incomplete ascertainment and position uncertainty beyond the registered limit as unknown. Exclude prediction times without the full forecast follow-up. Public station platforms help identify the historic network and do not locate individual work orders.

Extract waveform/GPS features and covariates available at each prediction time. Match units, channel mount and calibration, sample rate, position eligibility and successful observation support. Test a prevalence baseline, a maintenance-history-only policy where available, an amplitude or spectral rule, logistic, RF and TCN under the same forward-time and region rules.

[Publisher descriptor](https://www.nature.com/articles/s41597-019-0148-9) · [Source provenance](../DATASET_PROVENANCE_REPORT.md)

The canonical maintenance CSV contains scheduled work. Link and verify actual execution against separate records before using it as completed-work ground truth. The archive audit eliminated confirmed executed-work labels from the admissible cohort while retaining text and dated station matches as candidates. [Verification results](DR_TRAIN_MAINTENANCE_VERIFICATION.md)
