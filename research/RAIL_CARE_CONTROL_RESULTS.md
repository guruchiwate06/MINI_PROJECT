# RAIL-CARE v0.1 control results

The RTX 5070 laptop ran the [frozen control protocol](RAIL_CARE_CONTROL_PROTOCOL.md) with archived predictions at `16f9bfa1f0ab376c07546842fc169a656b887f31`. The replay reproduced all 64 v0 arm-by-condition totals at the primary endpoint. The published checksums match all four aggregate tables, and per-site outcomes sum to all 160 reported arm totals. [Evidence commit](https://github.com/guruchiwate06/MINI_PROJECT/commit/37577ab)

## Site recovery at one pass, three referrals and 5 m

Each column counts matches across 81 opportunities reusing nine physical sites. The permutation row gives the mean and range of 20 draws.

| Arm | Clean | Camera removed | Shift −10 m | Shift +10 m |
| --- | ---: | ---: | ---: | ---: |
| C01 RF | 28 | 28 | 28 | 28 |
| C02 RF + TCN, validation-selected | 36 | 36 | 36 | 36 |
| C03 Equal RF + TRACK-OT++ | 23 | 27 | 18 | 27 |
| C04 Availability-only | 23 | 28 | 18 | 27 |
| C05 Development mean-weight constant | 29 | 26 | 28 | 29 |
| C06 Validation-selected constant | 19 | 19 | 16 | 20 |
| C07 Block-permuted gate | 28.40 (27–32) | 28.00 (28–28) | 25.65 (23–28) | 29.00 (27–32) |
| C08 RAIL-CARE | 28 | 28 | 25 | 29 |
| C09 Locally adjusted RF | 35 | 35 | 35 | 35 |
| C10 Locally adjusted RF + TCN | 42 | 42 | 42 | 42 |
| Post-hoc constant test weight | 28 | 28 | 27 | 28 |
| Post-hoc constant test weight, with availability mask | 28 | 28 | 27 | 28 |

[Aggregate results](../model_training/rail_care/evidence/v01_controls/summary.csv) · [Site outcomes](../model_training/rail_care/evidence/v01_controls/by_site.csv) · [Permutation draws](../model_training/rail_care/evidence/v01_controls/permutation_outcomes.csv) · [Calibration weights](../model_training/rail_care/evidence/v01_controls/calibration.csv)

## What the controls show

- **Relative to a fixed weight.** The mean frozen auxiliary weight was 24.5% across the nine fits. This constant blend improved on equal fusion by six clean matches and ten matches under the −10 m shift. With camera removal, the spread gate kept two more matches than the frozen blend, and the availability-only gate matched the spread gate. The post-hoc test-matched controls tied the spread gate on clean data.
- **Relative to shuffled weights.** RAIL-CARE exceeded 4 of 20 clean draws, 3 of 20 draws under the −10 m shift and 7 of 20 draws under the +10 m shift. Each nonempty shuffle moved 5,229 to 5,718 of 7,287 eligible windows without moving weights onto unavailable positions. Camera removal tied all draws because no eligible weights remained. The draws preserve the measured weights on the same corridor and are descriptive.
- **Relative to the best vibration baseline.** Applying the existing local-background contrast to validation-selected RF + TCN increased clean recovery from 36 to 42. It gained matches at six physical sites, lost matches at two and tied at one. Its inputs are unaffected by perturbations to the TRACK-OT++ camera branch, so the repeated stress columns do not constitute additional evaluations of its vibration robustness.

The added controls provide no consistent evidence that the location-specific spread values improve site recovery at this endpoint. A fixed workload protocol and strong vibration baselines are the strongest supported manuscript contribution. Testing physical reliability would require an independently surveyed alignment reference. Confirming generalization requires an untouched corridor with synchronized vibration, imagery and point targets. [External data assessment](RAIL_CARE_PILOT_RESULTS.md#independent-validation-candidates)

## DR-Train provenance check

All 749 unexpected channel 6–8 files under LRV4306 match same-name LRV4313 files byte for byte. The audit also found 1,249 same-name exact copies across channels 1–5, which are inputs to the archived DR-Train features. The 749 extra-channel MAT containers expose readable `save_var` metadata. Full waveform integrity and canonical vehicle assignment require further verification.

The archived random split can separate duplicate traversal rows. The section and time blocking rules would keep identical filename keys together because they share dates and regions. Duplicate rows may still reweight training and test cohorts under those rules. Rebuild the cohort with verified vehicle identities and group duplicates by physical traversal before interpreting the archived AP as external evidence. The existing numbers are retained as results from the original local subset. [Cross-vehicle audit](../model_training/rail_care/evidence/dr_train_cross_vehicle_provenance.md)
