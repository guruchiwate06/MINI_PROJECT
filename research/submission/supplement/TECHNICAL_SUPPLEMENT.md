# Technical supplement
Beyond Average Precision in Onboard Railway Inspection

## S1 Historical development and data provenance

The initial Rail-VIVID work tested whether vibration, position and imagery could identify documented track features. Position-only performance and neighboring-window similarity motivated geographic and traversal separation. The original RF, CNN, TCN and self-supervised TCN runs established supervised and representation-learning baselines. The underlying corpus contains repeated observations on a controlled line. Scores from earlier split policies retain historical value and use a different estimand from the fixed-workload benchmark.

The frozen replay uses documented joints and turnouts on the common observation support. Within each fold, the prepared manifests separate traversal IDs, window IDs, candidate frame IDs and documented targets. Fold sectors share test traversal IDs across folds. Some held-out locations in one fold enter training in other folds on different runs. Archived camera envelopes used nominal geometry and assumed uncertainty. Timing matches and disjoint IDs cannot establish image-content independence or calibrated registration. Near-duplicate camera content and visible reference markers remain open. See the repository split audit, prepared manifest hashes and original score archive identified in the evidence manifest.

## S2 Models and controls

**RF and temporal baselines.** The random forest uses vibration descriptors. CNN and TCN families encode waveform or window context. The SSL-TCN route adds a learned temporal representation before downstream fitting. The paired replay includes validation-selected RF + TCN fusion and the exact 25-arm AP-to-recovery join. Axle RMS is a physical comparison with limited model complexity. In the seed-matched one-pass, three-referral and 5 m comparison, axle RMS, logistic regression and archived RF each recover 9/27.

**TRACK-OT++.** A sensor spectrum encoder and temporal transformer encode waveform windows. Projected image features, optional patch pooling and contextual attention provide image embeddings. A monotone warp adjusts nominal image position. The transport solver uses embedding mismatch and a chainage penalty, physical feasibility band, unbalanced mass handling and learned quality/fusion components. Cross-run consistency and validation-selected calibration were tested with held-out metadata controls. The original campaign includes 72 stress evaluations, and the later full ablation matrix contains 45 variant fits. Full TRACK-OT++ recovers 10/81 with primary greedy selection and 14/81 with exact additive selection. At three passes and 10 m, its equal-weight RF blend recovers 19/27 compared with 22/27 for local RF + TCN. These are scoped comparisons with fit reuse and missing historical arrays, including 32 of 81 original prediction bundles.

**RAIL-CARE.** Reliability scores modulate available modalities. Frozen mean weighting, modality omissions, spatial shifts and same-traversal block permutations test the adaptive-gating hypothesis. The clean gate recovers 28/81, the development mean-weight control 29/81 and the 1,000-shuffle mean 28.229 on the same sites. The controls fail to establish a gain for the tested adaptive weighting. The 26-image blinded pilot retains separate blank forms. Marker masking and placebo regions require independent annotations and the original camera encoder, checkpoint, preprocessing and aligned score lineage. Those attribution inputs remain unresolved.

## S3 Workload, mathematical checks and sensitivity

Window scores are aggregated on a shared 5 m chainage grid. The primary replay uses three referrals separated by more than 20 m, one traversal and 5 m matching tolerance. Matching maximizes cardinality then minimizes chainage error. Fixed-cardinality exact selection optimizes additive score, and score coverage uses a distinct surrogate. Their objectives operate without reference sites. One-to-one matching occurs after list selection. The exact policy recovers 42/81 for both local and moving-average RF + TCN. The historical greedy result is 42 and 41 respectively. The primary replay has 27 lists and nine physical sites. Figure S1 shows the two selectors.

@figure Fig3

The full sensitivity archive includes five budgets, three tolerances, ten origins for the primary geometry and alternative spacing. Local and moving average each lead at five origins. A 10 m grid reduces the local greedy count to 28/81 at 5 m tolerance. The leave-one-site range is −5 to +6 matches and leave-one-fold range −5 to +5. Neither is a sampling interval. The 25-arm comparison places the window AP leader tenth in the primary recovery ranking and outside the top recovery tie in three of six registered archival configurations. Exact objective improvement and target matching can diverge. The public tables include matched policy, test support and rank sensitivity. See the release's statistical audit, algorithm specification and full CSV index.

## S4 CITEF measured response

The independent physical exercise reuses four aligned CITEF traversals (nominal 40, 50, 60 and 75 km/h) on one line. The two severe corrugation intervals were selected from conspicuous signals and physically inspected. Distance-aligned axle-box measurements supported a paired comparison of 24–34 mm, 40–60 mm and broadband contrast. Short wavelengths improve the target-to-flank ratio in all eight paired comparisons. The short-band ratios range from 1.119 to 4.966. The comparison band's ratio exceeds one in one cell. The flanks have unknown defect status and the available inventory cannot support an independent route-wide defect recovery estimate. Figure S2 presents the paired observations.

@figure Fig5

## S5 DR-Train canonical archive and waveform verification

The archive has 6,873 grouped candidate traversals. Structural review excludes 555. Numeric QC sends 78 to review, leaving 6,240. On the RTX 5070, the canonical extraction processed 35,019 waveform streams in 115.60 minutes. GPS route screening admits 2,828, while no waveform-to-track registration clears the independent clock and geometry criteria. The two supported cabinet channels permit a label-free benchmark on 6,170 duplicate-controlled records. Figure S3 shows the eligibility levels.

@figure Fig6

The published verified archive is bound to a manifest and CRC/member checks. The independent array reader verified 175 five-channel comparisons over 35 distinct-key pairs. In each pair, distinct MAT-file hashes serialize equal native acceleration arrays. The corresponding GPS files are also byte-distinct and decode identically. Thirty-four pairs have different archived date identifiers. A separate GPS calendar check found neither archived date inside the decoded interval for these pairs under tested time interpretations. The actual acquisition causes remain unverified.

Five hundred seeded randomized partitions put an average of 11.22 known pairs across a calendar-date train/test boundary. Binding acquisition groups through the decoded-duplicate components gives zero known crossings, as does withholding the 70 implicated records. The original Phase III chronological cutoff crosses zero pairs. Using the same 956 clean test records, retaining duplicate records in the training reference changes the isolation-forest rank correlation to 0.9693 and leaves other archived scores near one. These scores contain no supervised outcomes. Figure S4 shows the randomized comparison.

@figure Fig7

## S6 Ranking stability and calibration

Label-free models use train-only robust scaling and compare amplitude, relative digital band powers, covariance and PCA-based scores, and isolation forest. Phase III tracks calendar holdouts, route holdouts, cross-vehicle shifts and perturbation sensitivity. In LRV4306 the missing-rear perturbation produces Spearman rank agreement of 0.935 for robust amplitude and 0.407 for PCA, with associated top-decile overlaps of 93.8% and 32.3%. These are repeated route-level scores. The comparable LRV4313 date-split has only four dates. Across 95 paired day/route/position/speed cells on nine dates, the lowest included digital band share is median 0.482 higher in LRV4313. The pinned report provides conditional date-block uncertainty. Sensor units, response and clocks remain confounded.

The nominal published rate near 1,600 Hz and median waveform count per GPS elapsed second of 1,651.617 and 2,048.004 do not establish actual hardware rates. Unknown capture extents, lag, drift and timestamp conventions affect the ratio. Calibration trace, clock anchors, measured speed and independently registered route geometry are necessary before physical wavelength transfer.

## S7 Maintenance and independent field evaluation

The Denise–Glenbury published study narrows possible source records to a Region 5 section and 2014–2015 study windows. Its preselected labels lack an audited joint link to executed work orders, measured track and full negative follow-up for the proposed 30-day endpoint. There are zero verified positives and negatives for that endpoint. The information request drafts seek executed dates, chainage, direction, rail side and coverage. Requests await human authorization.

The prospective fixed-workload protocol nominates one traversal per held-out corridor and fixes the survey digest, support, 5 m grid, three referrals, strict spatial separation and 5 m matching tolerance before labels are unlocked. Include a physical score, RF, base RF + TCN, moving average and local adjustment. Freeze scorer lineage and route blocks, and evaluate paired corridor differences. A second blind corridor tests replication. A larger independent corridor sample is required for population inference. Figure S5 distinguishes the three studies' evidence boundaries.

@figure Fig8

## S8 Reproduction and registry

The submission repository provides source hashes, exact archived configurations, all calculation code, source and generated CSVs and two separate matching implementations. Local raw measurements and checkpoints remain on the original execution host. The clean checkout replays public aggregates. Mathematical tests independently enumerate small problems to verify the selector and matching objectives. Raw archive verification reopens pinned MAT members using independent loaders. Missing original camera arrays and 32 prediction bundles limit full reconstruction. The Phase V research inventory links the detailed Phase II registry, historical experiment inventory, Phase IV claim-evidence table and independent benchmark gate reports. The release includes explicit negative and inconclusive findings and commands for public reproduction.
