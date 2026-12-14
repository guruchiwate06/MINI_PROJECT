# Unified inspection benchmark analysis protocol

## Rail-VIVID spatial study

Use the published joint run-and-site holdouts, frozen predictions, three fits per fold and the existing bounded chainage scorer. The primary setting stays one traversal, three referrals and 5 m localization tolerance. Rank on 5 m segments using the existing 20 m exclusion rule. Replicate the six established main-setting comparator totals before publishing a new result.

Compare RF, RF with local contrast, validation-selected RF + TCN, RF + TCN with local contrast, pure local contrast and a within-component moving average. Keep full TRACK-OT++ and the existing RAIL-CARE gate as comparisons. The moving average uses equal weights within 10 m and never crosses unsupported gaps. The local contrast uses the published 10–40 m neighborhood and retains the original score at an anchor if it lacks sufficient neighbors. The blend uses a fixed half weight on each term. Train-time detector weights and development-selected RF/TCN weights remain fixed.

Vary grid origins from 0 to 4.5 m in 0.5 m increments at the primary workload. Report coverage and coordinate sites retained under every origin to separate placement sensitivity from changing opportunity counts. At origin zero, use budgets 1, 2, 3, 5 and 10 and tolerances 5, 10 and 15 m. Do not tune on the resulting sensitivity grid. Describe speed and direction by published target speed and recorded run direction. Vertical grade and contemporaneous speed measurements require separate evidence.

The fixed-pass contrasts are retrospective. Include physical-site and fold outcomes alongside repeated-fit counts. Use the existing TRACK-OT++ vibration-input removal archives as a model-specific diagnostic. A matched vibration-omission comparison for RF and TCN requires inference from appropriately perturbed raw inputs. Report adaptive acquisition separately when route eligibility can be set before any future pass. Existing fixed-pass replays measure the number of traversals and common route distance.

## DR-Train manifest and matched benchmark

Check the publisher directory before assigning vehicle identity. Index each available local accelerometer and GPS file with SHA-256, size and CRC32. Compare the filename, byte length and CRC32 with the official ZIP index. The archive directory is evidence about publisher names and CRC32 values. A whole-archive checksum is verified only when the complete ZIP matches the publisher's length and MD5. Raw payload integrity and scientific signal validity are separate checks.

Normalize traversal identity by vehicle, date, sequence pair, region and direction. Keep the canonical match when a local copy is placed under the other vehicle. Collapse identical copies and flag distinct traversal identities that share a waveform payload, conflicting candidates for a channel or GPS, and missing expected channels. Keep source files and raw registries local. Confirm waveform dimensionality, finiteness, feasible sample counts, duration and GPS chronology before promoting a candidate into the benchmark. Keep the dataset-specific sensor maps and verify region and maintenance crosswalk independently of predictions. Region 4 remains outside maintenance evaluation unless its layout and crosswalk are validated.

For B02, score the same clean, deduplicated test rows for both training arms. Hold exclusions, label windows, prediction rule, training cutoff, feature definition and random seeds fixed. Compare a duplicate-containing training replay against a deduplicated training replay. Use independently defined dates, regions and physical traversal groups to block leakage, and separate scoring for single-class test cohorts. Report the train rows, distinct groups, AP and fixed-workload recovery for each slice, with matched deltas. Publish no revised AP until the candidate manifest, content QC and split checks finish. Historical DR-Train AP remains associated with the contaminated local feature cohort.

## Independent corridor

Freeze the trained detector revision, referral rule, matching tolerance, eligible survey extent and allowable tuning before examining independent outcomes. Document synchronization and sensor position, independently survey point targets, retain repeated traversals and record the evaluated route distance. Keep development and confirmatory acquisition separate. No external multimodal corridor was available for the present paper.
