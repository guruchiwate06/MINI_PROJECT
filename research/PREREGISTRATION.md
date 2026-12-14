# RAIL-CARE analysis plan

## Status

This plan fixes the first adaptive-fusion replay against follow-up commit `20c58f2be351b9f48cdad1021fc06bcb21c71dee`. The ablation matrix was completed at `0ecb50d6f00de82a08cf6dee33249037c013a3fe`. Rail-VIVID outcomes at these nine sites have already informed the design. Every result on these sites is retrospective. Register a separate version before accessing labels from an independent corridor.

## First experiment

The primary comparison is the transport-reliability gate against the existing equal RF + full TRACK-OT++ blend on clean Rail-VIVID scores. The endpoint is mean one-to-one matched sites per list at one traversal, three referrals and 5 m tolerance. The new method must also be compared with RF alone, standalone TCN and generic OT, and equal and validation-selected RF blends with full TRACK-OT++, TCN, generic OT and no drift. The availability-only gate uses the same input and tests the added value of weighting by spread.

Reuse the three published joint run/site holdouts and seeds 42, 43 and 44. Use the same 5 m segments, grid origin and common supported route as the fixed-referral replay. Rank by descending score, break ties by chainage and suppress referrals within 20 m of an earlier referral. Evaluate referrals with the published bounded one-to-one event scorer. Check the archived clean comparators numerically before publishing an output. Every condition holds RF and the simpler models fixed and changes only the full TRACK-OT++ input under test.

For the gate, the auxiliary weight is half the exponential of negative transport correspondence spread divided by 5 m. Its weight is zero when the camera is unavailable or no valid anchor correspondence exists. The 5 m scale is fixed from the benchmark segment size. The transport spread estimates model dispersion and has no independent physical calibration. The first gate uses no test labels, GPS predictors, surveyed marker distances or validation tuning. The existing global fusion comparators retain the validation-only window AP rule and RF-favoring tie-break. The replay assumes vibration is available to RF. Missing-vibration performance requires a separately validated fallback.

Report all arms and per-site outcomes. For clean and stress scenarios report site recovery, precision at the requested budget, actual referral count and localization error among matches. Report the 10 m tolerance, budgets 1, 2, 5 and 10, and camera-removal and signed 10 m image-offset stress as secondary results. Retain the same covered route and document budgets that cannot be filled. Synthetic offsets measure sensitivity to imposed shifts. Surveyed landmarks are required to measure real alignment error.

Average the three single-pass lists per fit and then equally across fits. Provide paired per-site effects and the number of distinct sites. Reference/treatment rows share nine physical sites across three spatial folds on one controlled corridor. Seeds, passes, windows and grid origins are repeated measurements. Use descriptive variation here and summarize independent corridors as separate clusters when available. A positive clean or stress contrast is a hypothesis for independent confirmation.

## Later experiments

Build a speed-conditioned vibration baseline only after verifying the speed source and vehicle-specific channel map. Evaluate cone masking against separately held-out annotations, and verify image correspondence using independently identified landmarks. Compare weighted aggregation and a sequential stopping policy against fixed one-, two- and three-pass policies. Freeze order, budgets, stopping thresholds and route support before replay. At each decision the policy may use only data acquired so far. Report traversed distance along with matched sites.

For DR-Train, inventory both instrumented vehicles and record missing files, missing GPS, excluded regions and single-class cohorts. Freeze event horizon, time embargo and section grouping. Compare maintenance-region ranking against prevalence and maintenance-history baselines. A synchronized camera-vibration corridor with independently surveyed point targets is required for multimodal confirmation. Track availability and limitations before opening confirmatory labels.
