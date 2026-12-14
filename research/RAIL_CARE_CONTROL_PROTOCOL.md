# RAIL-CARE v0.1 reliability controls

## Question and endpoint

Does the transport-spread signal help decide where to use auxiliary scores after accounting for average fusion weight and availability? This follow-up uses the same inspected Rail-VIVID corridor and the one-pass, three-referral, 5 m endpoint from the [v0 replay](RAIL_CARE_PILOT_RESULTS.md). The method and controls were fixed before generating v0.1 outcomes. Treat all comparisons as retrospective. The full TRACK-OT++ diagnostics measure modeled spread. A narrow estimate can be spatially wrong.

Reuse all three outer folds, the three seeds per fold, the common covered route, and the same clean, missing-camera and signed 10 m shift conditions. Apply the original 5 m segment grid, 20 m exclusion rule and bounded one-to-one scorer. Report the four stress conditions separately and retain per-site outcomes. All methods see the same held-out run, route coverage and inspection budget. RF and TCN see their original vibration input in the camera stress cases.

## Arms

| ID | Arm | Rule |
| --- | --- | --- |
| C01 | RF | Published RF ranking |
| C02 | RF + TCN, validation-selected | Select the fixed RF/TCN weight by development AP |
| C03 | RF + TRACK-OT++, equal | Fixed half weight on each detector |
| C04 | Availability-only fusion | Half weight on TRACK-OT++ only when the gate has a valid correspondence |
| C05 | Development mean-weight constant | One fixed weight per fit, the mean v0 auxiliary weight over all development windows, including zeros |
| C06 | Validation-selected constant | Existing RF + TRACK-OT++ AP grid on known binary development rows. RF weights 1, 0.75, 0.5, 0.25 and 0, with ties favoring RF. |
| C07 | Block-permuted gate | Shuffle the eligible window weights in chainage order within each traversal and scenario. Use 20 m blocks, swapping between blocks with equally many eligible windows. Keep unavailable positions at zero and preserve the weight multiset. Use seeds 1201–1220. |
| C08 | RAIL-CARE | The original observation-dependent spread gate |
| C09 | Locally adjusted RF | Existing local-background contrast rule applied to RF segment scores |
| C10 | Locally adjusted RF + TCN | Apply the same local-background contrast rule to the C02 ensemble |

Include two descriptive controls that use unlabeled held-out score metadata. One assigns the global mean test weight to all windows. One assigns the mean of positive test weights to eligible windows and zero to the rest. The second retains the gate's availability mask and exact mean weight in each fit and scenario. Do not interpret either test-weight diagnostic as a deployable frozen policy. The locally adjusted arms reuse the existing background-contrast routine and keep its parameters fixed.

Before reporting, verify the original 16 v0 arms in all four conditions at the primary endpoint. Compare C08 with C05, C06 and each C07 draw, and with C02 and C10 for operational ranking. Report how many positively weighted windows changed under the permutations. In the removed-camera case, no weights can move. Report the permutation range and mean as descriptive sensitivity. The same nine sites and archived runs underlie all draws. No independent replication or formal permutation test is claimed.
