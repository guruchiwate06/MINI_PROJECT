# Rail-VIVID Phase IV master report

The defensible main paper is a **retrospective benchmark for workload-constrained site recovery**. Rail-VIVID shows that a detector leading in window AP can rank tenth at the same fixed inspection workload. Local RF + TCN and simple smoothing tie under exact selection. A separate DR-Train reproducibility result confirms 35 exact decoded acceleration-and-GPS pairs and shows how grouping choices affect exposure.

1. **Source branch and commit.** `research/rail-bench-phase3` at [4be03cf](https://github.com/guruchiwate06/MINI_PROJECT/commit/4be03cf83b626b8adde3e40354f49c0e1fd1948c).
2. **Dependency graph.** Historical Rail-VIVID modeling, decision benchmark, CITEF and DR-Train branches and their admission gates. [Graph](RESEARCH_DEPENDENCY_GRAPH.md)
3. **Data custodians.** Dataset authors, Denise–Glenbury authors and Pittsburgh Regional Transit records routes were verified. [Contacts](DATA_CUSTODIAN_REGISTER.md)
4. **External requests.** Three targeted drafts seek source records, exact joins, timing, execution and follow-up. Outreach is `BLOCKED_AUTHORIZATION`. [Drafts](DATA_ACCESS_REQUESTS.md)
5. **Dataset admission.** Zero independent datasets cleared the full endpoint. `BLOCKED_DATA`. [Search](GLOBAL_DATASET_DISCOVERY.md) · [Candidate matrix](DATASET_ADMISSION_MATRIX.csv)
6. **Duplication and leakage.** `COMPLETE_POSITIVE_RESULT` for independent equality across 175 channels and 35 GPS comparisons and for randomized crossing risk. Zero of the known pairs cross the actual chronological boundary. [Readback](DECODED_DUPLICATE_VERIFICATION.md) · [Leakage](DUPLICATE_LEAKAGE_ANALYSIS.md)
7. **Timing and calibration.** `COMPLETE_INCONCLUSIVE_RESULT` on the cause of the 1,651.617 versus 2,048.004 sample/GPS-second ratios. Physical transfer is `BLOCKED_DATA`. [Timing](SENSOR_TIMEBASE_AUDIT.md) · [Calibration](CALIBRATION_EVIDENCE.md) · [Registration](WAVEFORM_REGISTRATION_PROTOCOL.md)
8. **Camera.** Packet located. Zero completed independent reviews means `BLOCKED_ANNOTATION`. Model attribution also `BLOCKED_DATA`. [Lineage and eligibility](CAMERA_SHORTCUT_VALIDATION.md) · [Reviewer instructions](CAMERA_REVIEWER_INSTRUCTIONS.md)
9. **Statistics.** Site, fold, rank, grid, budget and selector sensitivities are `VERIFIED_COMPLETE`. Superiority over smoothing remains `COMPLETE_INCONCLUSIVE_RESULT`. [Statistics](STATISTICAL_STRENGTHENING.md) · [Math](MATHEMATICAL_FORMULATION.md) · [Sensitivity](ROBUSTNESS_AND_SENSITIVITY.md)
10. **Independent evaluation.** Sealing and scorer infrastructure exercised on synthetic cases, `VERIFIED_COMPLETE`. Real field benchmark is `BLOCKED_DATA`. [Protocol](INDEPENDENT_BENCHMARK_PROTOCOL.md)
11. **Literature.** Established location-aware metrics and optimization, with a bounded update to archive-specific findings. [References](LITERATURE_VERIFICATION.md) · [Duplicate novelty](DUPLICATE_NOVELTY_ASSESSMENT.md)
12. **Main manuscript.** [Beyond Average Precision in Onboard Railway Inspection](manuscript/BEYOND_AVERAGE_PRECISION.md)
13. **Technical supplement.** [Phases I–IV evidence](manuscript/TECHNICAL_SUPPLEMENT.md)
14. **Venues.** Railway Engineering Science is the closest journal fit. IWSHM 2027 is the workshop candidate with a verified current abstract deadline. [Venue matrix](PUBLICATION_VENUES.md)
15. **Adversarial review.** Objections, dependencies and claim dispositions across five technical perspectives. [Peer review](HOSTILE_PEER_REVIEW.md)
16. **Claim matrix.** [Statement-level scope and status](CLAIM_EVIDENCE_MATRIX.md)
17. **Blockers.** Independent route-complete data, as-built work orders and follow-up, timebase/calibration and human/camera lineage. There are zero verified DR-Train maintenance positives and negatives. [Ground-truth protocol](GROUND_TRUTH_ADMISSION_PROTOCOL.md) · [Evidence register](GROUND_TRUTH_EVIDENCE_REGISTER.csv)
18. **GitHub.** [Phase IV branch](https://github.com/guruchiwate06/MINI_PROJECT/tree/research/rail-bench-phase4/research/phase4) · [First raw readback](https://github.com/guruchiwate06/MINI_PROJECT/commit/1c5b10c970fa53c6866415a7519e30b78a0ace30) · [GPS-only audit](https://github.com/guruchiwate06/MINI_PROJECT/commit/3979e535b2cb43c0374008ec8d1a23fc0b29a64c).
19. **Tests.** Local Phase II 2/2, Phase III 14/14, Phase IV 7/7, published release checker and full Phase III/Phase IV public replay pass. Zero final local test failures. [Reproduction](REPRODUCTION.md) · [Branch CI](https://github.com/guruchiwate06/MINI_PROJECT/actions?query=branch%3Aresearch%2Frail-bench-phase4)
20. **Verdict.** Ready for coauthor review as a scoped benchmark and reproducibility manuscript. Broader validation awaits one blind replication corridor. Robust population inference requires additional independent corridors. Independent CITEF corrugation and DR-Train archive audits support their own endpoints.

No historical paper was overwritten. The fresh manuscripts are editable Markdown drafts. No raw source arrays, reviewer files or private traversal-level results are included.
