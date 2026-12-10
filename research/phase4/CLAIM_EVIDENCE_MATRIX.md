# Claim and evidence matrix

| Claim | Status | Evidence and scope |
| --- | --- | --- |
| Fixed-workload ranking differs from window AP | `COMPLETE_POSITIVE_RESULT` | In the scoped 25-arm archive, the AP leader becomes tenth by one-pass site recovery. [Join](generated/ap_recovery.csv) |
| Local RF + TCN beats raw RF + TCN in the primary replay | `COMPLETE_POSITIVE_RESULT` | 42 versus 36 of 81 repeated opportunities. Within one corridor. [Paired audit](STATISTICAL_STRENGTHENING.md) |
| Local scoring clearly beats a 10 m moving average | `COMPLETE_INCONCLUSIVE_RESULT` | 42 versus 41 with greedy, 42 each under exact, five origins each. [Sensitivity](ROBUSTNESS_AND_SENSITIVITY.md) |
| Full TRACK-OT++ leads the primary benchmark | `COMPLETE_NEGATIVE_RESULT` | Full greedy recovery 10/81 and exact 14/81. The alternative three-pass fusion comparison also trails local RF+TCN 19 to 22. [Historical replay](../OPTIMIZATION_RESULTS.md) |
| RAIL-CARE adaptive gate establishes a benefit | `COMPLETE_NEGATIVE_RESULT` | 28/81 versus frozen mean 29/81 and 1,000-shuffle mean 28.229. [Controls](../STATISTICAL_ANALYSIS.md) |
| Exact selection improves the additive objective | `COMPLETE_POSITIVE_RESULT` | Equal-cardinality summed scores weakly improve where tested. Site recovery can improve, tie or decline. [Exact policy audit](../OPTIMIZATION_RESULTS.md) |
| CITEF short wavelength band gives higher physical contrast | `COMPLETE_POSITIVE_RESULT` | All eight paired cells for two preselected severe corrugation intervals and four traversals. [CITEF](../phase2/CITEF_WAVELENGTH_RESULTS.md) |
| Native decoded DR-Train duplicates | `COMPLETE_POSITIVE_RESULT` | 35 distinct-key pairs with exact five-channel and GPS equality. [Independent readback](DECODED_DUPLICATE_VERIFICATION.md) |
| Published dates prevent DR-Train duplicate crossing | `COMPLETE_NEGATIVE_RESULT` | 11.22 mean known pairs crossed in randomized date grouping. Actual chronological boundary crossed zero. [Leakage](DUPLICATE_LEAKAGE_ANALYSIS.md) |
| GPS time reveals verified original acquisition dates | `COMPLETE_INCONCLUSIVE_RESULT` | Both nominal dates fall outside GPS calendar span in all pairs under both tested timezone rules. [Date audit](evidence/duplicate_recorded_dates.json) |
| Exact hardware calibration, 24–34 mm transfer | `BLOCKED_DATA` | No verified timing and chainage registration. [Timing](SENSOR_TIMEBASE_AUDIT.md) |
| Prospective DR-Train maintenance prediction | `BLOCKED_DATA` | Zero verified positive or negative units. [Admission](GROUND_TRUTH_ADMISSION_PROTOCOL.md) |
| Camera marker pilot packet exists | `VERIFIED_COMPLETE` | 26 images and two verified blank forms. [Camera audit](CAMERA_SHORTCUT_VALIDATION.md) |
| Camera marker visibility or dependence | `BLOCKED_ANNOTATION` and `BLOCKED_DATA` | Zero filled reviews. Missing original attributable model lineage. [Camera audit](CAMERA_SHORTCUT_VALIDATION.md) |
| Independent field benchmark | `BLOCKED_DATA` | Tested scorer and protocol, zero admitted field datasets. [Independent protocol](INDEPENDENT_BENCHMARK_PROTOCOL.md) |
| Custodian outreach | `BLOCKED_AUTHORIZATION` | Prepared requests, no contacts made. [Requests](DATA_ACCESS_REQUESTS.md) |
