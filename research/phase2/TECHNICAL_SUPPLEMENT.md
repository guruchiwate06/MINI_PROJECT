# Beyond Average Precision in Onboard Railway Inspection
## Phase II technical supplement

Rajguru Chiwate, Sanket Deka, Shaunak Rane, Yash Pandit and Pranav More
School of AI & Future Technologies, Universal Ai University, Karjat, Maharashtra, India
rajguru.chiwate@universalai.in, sanket.deka@universalai.in, shaunak.rane@universalai.in, yash.pandit@universalai.in, pranav.more@universalai.in

### Abstract

A limited inspection list measures a different outcome from ranking overlapping vibration windows. This supplement extends the Rail-VIVID retrospective benchmark with a matched training-objective comparison, a synthetic location-error analysis, an acquisition and visit sensitivity table, and an independent vibration measurements at two CITEF corrugation intervals. The primary training-objective comparison yielded identical site recovery at three referrals and 5 m even though average precision varied. Synthetic coverage had configuration-dependent effects. The external measurements concern two preselected corrugation intervals. The measured 24–34 mm band gave larger interval-to-flank contrast than broadband RMS in all eight checked cells. A full survey is needed to estimate field accuracy.

### 1. Benchmark definition and prior results

A referral list consists of at most K observations on a metric candidate grid inside observed support, with pairwise distances greater than the registered separation. Match the list to independently documented feature locations one to one within the tolerance, maximizing matched count and then minimizing total absolute error. Report target opportunities, covered kilometres, referrals submitted and matches separately. The primary archived replay uses one traversal, K = 3, 5 m tolerance, 5 m spacing between grid positions and 20 m exclusion. To avoid geographic and acquisition leakage, use the frozen cross of distinct train/test traversal pools and spatial sectors. Shared test traversals, model fits and repeated passes are grouped.

Rail-VIVID documents seven joints and two turnouts on a single corridor. The principal historical comparison recovered 42 out of 81 repeated opportunities for local RF + TCN, 41 for moving-average RF + TCN, 36 for the unadjusted blend and 10 for full TRACK-OT++. Exact additive selection ties the first two at 42. Grid-origin changes can reverse that ordering. This establishes sensitivity to the score-to-referral rule on this corridor. It supports cautious comparison of physical site recovery with average precision.

### 2. Site weighting under a matched architecture

We held fixed the 66 features, standardization fit only to eligible training windows, L2-regularized logistic model and test scorer. The site-balanced objective gives each positive training site equal mass and gives negatives half of the total mass. Positive weights are inversely proportional to each site's eligible window count. Negative windows have equal weight. Site identifiers enter only the training weights. Uniform-window and class-balanced logistic and archived seed-42 RF are comparators. The folds use matched test support on the shared traversals. The experiment freezes one pass, K = 3 and 5 m as primary and reports the full registered grid.

<!-- generated: site table -->

The site-balanced and class-balanced fits tie at every physical site's primary recovery count. Uniform weighting gains one opportunity at site 5 and loses one at site 1 compared with site weighting. Training counts spanned 87 to 99 positive windows per site, so balancing changes their weights modestly. Higher AP for the RF reference did not give more primary matches. These are paired retrospective results for nine sites on one corridor. They do not establish equivalence or an expected effect on a new corridor.

### 3. Location uncertainty and inspection resources

The simulator generated 60 clustered and 60 spread layouts, each with three targets, a three-referral budget and the same 8 m matching radius for every policy. Within each layout, additive methods used fixed noisy spatial scores. Expected and worst-shift coverage used an additional finite joint scenario model. The latter maximized the least training shift-group mean across offsets of −12, 0 and +12 m. Both coverage policies received identical scenarios, and all methods shared the evaluation worlds. The recorded tail metric is the minimum among each layout's realized held-out worlds, averaged by layout. It differs from the training objective.

<!-- generated: uncertainty figure -->

Exhaustive enumeration supplies exact solutions for its finite candidate sets. Across layouts and displacements there was no dominant policy. The archived acquisition resource surface is also conditional: eligible kilometres are a distance proxy and referrals are potential visits. It reports a three-dimensional frontier on the score arms currently available, with the same retrospectively defined support. Actual dispatch, access and on-track inspection time require operator measurements.

### 4. Independent CITEF corrugation response

The CITEF dataset records onboard axle-box acceleration and Doppler positioning on a different field corridor. The frozen component analysis averages the two vertical channels' within-metre dynamic RMS and takes the median across the target interval or its flanks. It compares each target median to the geometric mean of nearby equal-length flank medians, separated by a 10 m buffer. The two severe intervals were selected after conspicuous noise and then physically inspected. The four completed traversals use two directions and four nominal speeds. Their comparison flanks are unlabeled.

<!-- generated: CITEF table -->

The spectral check resamples measured distance onto a 4 mm grid, applies a Hann taper within each metre and sums Fourier band power. The 24–34 mm band brackets the published photo-based estimate near 28.5 mm. It gave stronger contrast than broadband RMS in all eight pass–interval cells. The narrow-band ratio exceeded one in eight cells, broadband in six and the comparison band in one. All source checks and coverage criteria passed. The component test measures a physical response at selected intervals. It supports neither route-wide accuracy nor an external comparison of the Rail-VIVID referral policies. The two unique intervals belong to one external line. DR-Train, with a maintenance work-order endpoint, is reported separately and remains blocked on canonical integrity and a historically verified location/episode linkage.

### 5. Reproduction, limitations and publication scope

The release includes exact frozen configurations, verified source and output hashes, per-site and per-setting comparisons and an independent audit of the committed aggregates. Missing exact image predictions and 32 transport fit bundles constrain the wider replay. Mechanistic claims about visual survey cones require blinded marker annotations and original or explicitly regenerated model inputs. Empirical calibration of location error requires independently measured landmarks. Prospective confirmation requires an independent survey with complete eligible support, locked model and protocol, grouped repeated observations and a frozen analysis plan.

A focused benchmark and retrospective case study can be submitted on its observed scope. Classical spatial selection and decision-focused learning have prior literature. The simulation and training comparison are refinements of the evaluation. Independent algorithm superiority requires new paired evidence against strong comparators.

### References and evidence

1. Rail-VIVID descriptor. https://doi.org/10.1038/s41597-026-07555-y
2. CITEF Railway Track Corrugation Database. https://doi.org/10.5281/zenodo.16569018
3. CITEF companion methods and inspected segments. https://doi.org/10.3390/math13172815
4. Krause et al. Robust Submodular Observation Selection. https://www.jmlr.org/papers/v9/krause08b.html
5. Elmachtoub and Grigas. Smart “Predict, then Optimize”. https://doi.org/10.1287/mnsc.2020.3922
6. Development experiments, source and published evidence. https://github.com/guruchiwate06/MINI_PROJECT/commit/9d38e15bebba51fce659c85ed3a6ce694f5fa0ba
7. Complete CITEF broadband evidence. https://github.com/guruchiwate06/MINI_PROJECT/commit/343747dcea4457fae3abeda071cf66ce1447ff3b

8. Complete spatial-wavelength evidence. https://github.com/guruchiwate06/MINI_PROJECT/commit/01033fcd52d114767b724f2c4c4d0a581f60eb5c

AI assistance supported code authoring, evidence organization and drafting. The research authors should verify the results, disclosure, interpretation and contribution statements before submission.
