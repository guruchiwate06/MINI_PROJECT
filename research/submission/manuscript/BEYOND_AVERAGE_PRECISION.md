# Beyond Average Precision in Onboard Railway Inspection

@title-page

## Abstract

Onboard railway detectors rank overlapping signal windows, while inspection crews can visit only a limited number of physical locations. We evaluate this decision by mapping window scores to common track support, selecting a spatially separated referral list and matching referrals one-to-one with documented features. On Rail-VIVID, the window average precision leader among 25 archived scoring arms ranks tenth by site recovery at one traversal, three referrals and 5 m matching tolerance. Local adjustment of Random Forest and temporal convolutional network scores recovers 42 of 81 repeated site opportunities, compared with 36 for the unadjusted blend and 41 for spatial moving-average smoothing. Exact additive selection ties the two spatial rules at 42. The local and moving-average rules each lead at five of ten grid origins. The repeated opportunities represent nine physical sites on one corridor. The results support reporting both ranking quality and site recovery at an explicit inspection workload, with a simple spatial baseline and shared observation support.

**Keywords** railway inspection, fixed workload, site recovery, localization, spatial evaluation, vibration

## 1 Introduction

An onboard detector can place several high-scoring windows around one joint. Those windows contribute individually to average precision (AP), whereas a crew can recover at most one documented location by visiting that joint. Successful ranking also does not determine whether the best-scoring candidate lies close enough to find the feature. Chainage, workload and candidate spacing intervene between a detector score and a field visit. Rail-VIVID offers co-recorded vibration, camera and positioning for testing this conversion on documented track features [1].

We ask three questions. Does the ranking by window AP carry over to physical site recovery at a fixed workload? How sensitive is site recovery to the selection rule, matching tolerance and spatial grid? How well do simple vibration and smoothing baselines perform under the same constraints? The contribution is a reproducible procedure for comparing these outcomes on shared railway observation support, together with evidence on where the model and policy ordering changes. The experiment is a retrospective evaluation of one corridor. The technical supplement gives the evidence chain for related sensing and archive checks.

## 2 Related work

Train-mounted vibration can recover information about track condition. Lederman et al. combined vibration from in-service light rail vehicles for track monitoring [2]. Phusakulkajorn et al. linked axle-box responses to field-inspected surface features along the Iron Ore Line [3]. Rail-VIVID provides synchronized onboard sensing and a controlled physical feature inventory [1]. These studies motivate a common evaluation support that constrains all methods to the same eligible observations.

Free-response receiver operating characteristic analysis explicitly rewards localization and penalizes misplaced marks [4]. Event-based audio evaluation likewise uses localization collars alongside segment measures [5]. Budgeted maximum coverage and weighted interval scheduling formulate distinct spatial or temporal selection objectives [6, 7]. Decision-focused learning formalizes the wider distinction between prediction accuracy and downstream objective value [8]. Our evaluation combines established operations in a railway workflow. We compare model ordering under a fixed trip and referral allowance, exclude unsupported route segments, and use one-to-one physical matching after score-only selection. This permits different score and selection rules to be compared against the same field-inspired endpoint.

## 3 Inspection decision and evaluation

Let x be chainage in metres on a directional track segment, and w index detector windows from traversal t. A frozen rule maps eligible window scores to scores sᵢ on a regularly spaced candidate grid xᵢ. S denotes the common observed track support. Only grid cells admitted by the shared eligibility mask can enter a list. The documented target coordinates form T within eligible support.

For a budget K, the deployed list uses binary selection variables zᵢ. There are at most K selected locations, with any pair at or below separation d incompatible. The exact additive policy first maximizes feasible list cardinality and then the summed scores at that cardinality. On tied utility, it uses the lexicographically earlier ordered list. The greedy policy processes scores in decreasing order with chainage as its tie break, accepting a location when it satisfies spacing from the accepted list. Both policies use scores and geometry alone.

@equation selection

After dispatch selection, let R be the selected chainages. Matching considers only pairs within tolerance τ. Each referral and target can participate in at most one match. Maximize the count H, then minimize summed chainage error among matchings with that count. Report H and N = |T|, recovery H/N, referral efficiency H/|R| and mean error among matched referrals. When N, |R| or H is zero, the corresponding ratio is undefined. These definitions keep feature recovery distinct from a surveyed-negative false referral rate. Figure 1 illustrates the separation between selection and scoring.

@equation matching

@figure Fig1

## 4 Data and experimental protocol

The Rail-VIVID experiment retains twenty repeated traversals over a 1.4 km railway corridor with six vertical acceleration channels acquired at 2 kHz, synchronized imagery and interpolated positioning [1]. The primary common support contains seven joints and two turnouts. A documented feature is an inspection target in this benchmark. The full condition of other track points was not independently inventoried.

The historical folds group windows by both traversal and geography. Within folds, train, validation and test hold out disjoint traversals and physical targets. The same test traversals recur between spatial folds. Train-side preparation and validation-side fusion selection restrict the archived fit. The site map informed the historical partitions, and test results were examined during project development. We use the fixed historical archive as a paired retrospective replay.

The primary comparison uses one traversal, three referrals, a 5 m grid at zero origin, inter-referral separation strictly greater than 20 m and 5 m inclusive matching tolerance. It reuses three fits and three test traversals per held-out sector. The resulting 27 lists cover 81 site opportunities. The archived scores include Random Forest (RF), temporal convolutional networks (TCN), a validation-selected RF + TCN blend, local background adjustment, a 10 m radius moving-average rule, full TRACK-OT++ and RAIL-CARE. We also reproduce a distinct seed-matched comparison with simple axle root-mean-square (RMS) vibration and logistic regression. Quantitative analyses use the public input files and grouping definitions in the accompanying evidence manifest.

**AI assistance.** OpenAI Codex assisted with drafting, editing, evidence reconciliation, and figure and document generation. Antigravity assisted with running and checking bounded research jobs on the project laptop. The authors must review the manuscript, code and evidence and confirm this disclosure before submission.

## 5 Results

### 5.1 Window average precision and site recovery

In the 25-arm archived fusion and standalone comparison, the highest mean window AP is 0.4474. That arm recovers 0.926 sites per list and ranks tenth at one pass and 5 m. The best site recovery is 1.333 per list. Window AP and site recovery have a descriptive Spearman rank association of 0.694 across these related arms. The same AP leader falls outside the highest-recovery set in three of six tested pass and tolerance configurations. At 10 m tolerance it belongs to the best-recovery set at each pass count. Geometry changes which ranking is operationally relevant. Figure 2 shows the primary rank comparison. The experiment assesses score and model ordering under this target and support definition.

@figure Fig2

### 5.2 Baselines and selection policy

Local RF + TCN recovers 42 of 81 with greedy selection. The unadjusted blend recovers 36 and the 10 m moving average 41. Exact additive selection recovers 42 for both spatial adjustments. Full TRACK-OT++ has 10 greedy matches and 14 exact matches. RAIL-CARE has 28 greedy matches and 29 exact matches. Table 1 reports matched workload results. On the smaller seed-matched reference, axle RMS, logistic regression and RF each recover nine of 27. The physics-based baseline establishes a low-cost comparison under the same referral budget.

@table primary_workload

### 5.3 Sensitivity and repeated units

At the primary budget and tolerance, each spatial adjustment leads at five of ten grid origins. With the recorded lists held fixed, leaving out a site shifts the local-minus-moving-average contrast from a five-match deficit to a six-match lead across the possible deletions. Among budgets one, two, five and ten at 5 m tolerance and zero origin, greedy smoothing leads the local rule. A 10 m grid gives the local rule 28 of 81 with greedy selection, compared with 42 at 5 m. Widening the evaluator's tolerance on a fixed list can only preserve or increase cardinality. Changing the selection budget or grid can replace referrals. We interpret the origin and grid results as robustness checks on the same sites. Figure 3 summarizes the grid, budget and tolerance sensitivities.

@figure Fig4

## 6 Independent supporting studies

The CITEF recordings support a distinct physical response experiment. Across four measured traversals and two preselected severe corrugation intervals, the 24–34 mm wavelength band gives larger target-to-flank ratios than broadband vibration in all eight paired comparisons. The flanks have unknown condition and the cases were symptom-selected [9]. The result supports a narrow-band response on surveyed examples. The supplement reports the pairing, measured spatial support and scope of this experiment.

The DR-Train work addresses archive reproducibility. The independently read subset confirms 35 distinct-key pairs with identical decoded acceleration and GPS arrays in files with distinct hashes [10]. Randomizing by archived calendar date splits an average of 11.22 known pairs. The actual chronological evaluation splits zero. A prospective maintenance outcome requires executed work orders with measured-track linkage and complete follow-up. The published Denise–Glenbury study uses a distinct selected classification endpoint [11]. We provide the archive details in the supplement.

## 7 Discussion

AP is useful for ranking and evaluating detector outputs at window level. Site recovery answers how many unique documented targets a finite list can locate, which depends on score concentration, spacing, localization and the observed track. The leading AP arm can perform well when the localization tolerance increases, illustrating why the tolerance belongs with every reported workload result. An exact score optimizer can improve its own objective while leaving the number of matches unchanged or reducing it. The ranking differences and simple controls are therefore more informative here than an architecture-superiority claim.

Crew effort in this study is represented by visits and traversal count. Track access, travel time, inspection duration and downstream repair value require separate operator evidence. A prospective collaboration should define the route support and held-out sites independently, fix a workload and tolerance before revealing outcomes and report paired results by corridor.

## 8 Limitations

The 81 opportunities repeat nine sites on one corridor. Traversal IDs recur across folds, and seeds, tolerance settings and grid origins reuse the same physical support. The analysis is descriptive and supplies no between-corridor variance estimate. The experiment uses a historical exposed archive, an incomplete negative track inventory and documented targets that are primarily joints and turnouts. Of 81 legacy prediction bundles, 32 are missing. The original camera lineage and independent marker annotations remain unavailable, which limits modality attribution. The CITEF examples support a physical signal comparison and the DR-Train audit supports provenance. An independent corridor replay, verified DR-Train maintenance labels and calibrated waveform timing and chainage registration remain outstanding.

## 9 Conclusion

The choice of inspection workload and localization criterion changes empirical model ordering on Rail-VIVID. The primary replay demonstrates a clear window AP versus site recovery difference and a practical tie between two simple spatial score rules. Reporting both endpoints with their common support, repeat structure and referral policy makes the comparison interpretable and reproducible. A blinded second corridor would test whether the ranking difference transfers.

## Declarations

**Data availability.** The original Rail-VIVID, CITEF and DR-Train releases are available from the dataset providers. The public evidence manifest references derived tables and hashes. Reviewer imagery and private traversal joins remain under local custody.

**Code availability.** The scoring specification, benchmark scripts and aggregate reproduction checks are available in the project repository on the submission branch. The pinned archived prediction replay regenerates the published spatial result tables. Some historical predictions and trained artifacts are unavailable.

**Author contributions, competing interests, funding and acknowledgments.** These statements are pending confirmation by the authors. The accompanying templates request the relevant information.

@references
