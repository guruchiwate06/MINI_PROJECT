# Rail-VIVID publication assessment

Keep the paper centered on fixed-workload inspection. At three visits and 5 m, local RF + TCN recovered 42 and moving-average RF + TCN recovered 41 of 81 repeated opportunities. Exact additive selection ties them at 42. Plain RF + TCN recovered 36, RF 28 and TRACK-OT++ 10. These comparisons reuse nine joints and turnouts on one corridor. Table captions should distinguish physical sites from repeated opportunities and state the matching rule. [Frozen results](../phase2/CURRENT_RESEARCH_STATE.md) · [Reproduction audit](../phase2/INDEPENDENT_REPRODUCTION_REPORT.md)

CITEF's 24–34 mm band improved target-to-flank contrast in all eight paired observations across two preselected intervals and four traversals. Flank condition is unknown. The four-way 9/27 site-weighting tie, shuffled-weight controls, and referral-selection sensitivities belong alongside the physical result. The primary benchmark does not establish TRACK-OT++ superiority. [CITEF results](../phase2/CITEF_WAVELENGTH_RESULTS.md) · [Controls](../phase2/DECISION_AWARE_LEARNING_RESULTS.md) · [Prior review](../phase2/HOSTILE_PEER_REVIEW.md)

Phase III's strongest increment is the finding that 70 traversals contain repeated decoded waveforms despite distinct waveform-file payload hashes. The shared-support benchmark kept 6,170 passes and quantified rear-channel sensitivity and cross-vehicle/time distribution shift. Different samples-per-GPS-second ratios and unverified amplitude units limit physical transfer. The DR-Train authors already assessed repeated waveforms, and sparse change detection and VAE scoring also used the Pittsburgh measurements. Place the new evidence and reproducible audits in a supplement to the workload benchmark. [Phase III results](LABEL_FREE_BENCHMARK.md) · [Dataset descriptor](https://pmc.ncbi.nlm.nih.gov/articles/PMC6690915/) · [Sparse track monitoring](https://www.sciencedirect.com/science/article/abs/pii/S0888327016305167) · [DR-Train VAE report](https://rosap.ntl.bts.gov/view/dot/63610/dot_63610_DS1.pdf#page=2)

## Manuscript revisions for author review

1. Put the fixed operating point, moving-average comparator and exact-selection tie in the abstract and main table. Preserve the frozen counts.
2. Describe CITEF as an external physical response check and DR-Train as a separate waveform study. Give each evidence source its own endpoint and uncertainty.
3. Add the cohort flow, exclude invalid support explicitly and describe the timing, mounting and calibration limits.
4. Report the independently confirmed Beechview project and the missing measured-track linkage. Keep prospective outcome performance in the protocol.

## Reviewer risks

| Question | Current evidence | Resolution |
| --- | --- | --- |
| Is the lead meaningful at three visits? | One recovery separates the historical replay and exact selection produces a tie | Blinded comparison on independently surveyed corridors |
| Are the 81 outcomes independent? | Repeated tests on nine documented sites | Group by surveyed site and independent corridor |
| Does TRACK-OT++ earn its complexity? | Conditional controls and weak fixed-workload primary result | Predeclared condition and independent test support |
| Could cones drive the camera? | 26-image blinded staging | Actual reviewer annotation, pixel intervention and model lineage |
| Will the physical band transfer? | Two selected CITEF intervals | Dated geometry, waveform registration and blinded target survey |
| Is DR-Train an external detector benchmark? | Confirmed independent waveform resource | Comparable point features and a prospective common budget |
| Is maintenance forecasting evaluable? | Verified project, unresolved data join | Executed ledger, historic chainage reference, rail side and complete follow-up |

[Phase III claim matrix](CLAIM_EVIDENCE_MATRIX.md) · [Prospective external validation](../phase2/EXTERNAL_VALIDATION_PROTOCOL.md)
