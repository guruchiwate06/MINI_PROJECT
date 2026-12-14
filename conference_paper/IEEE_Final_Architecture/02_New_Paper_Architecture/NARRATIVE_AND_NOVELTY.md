# Narrative decision and novelty

**Recommended working title** — Beyond Average Precision: Workload-Constrained Physical Site Recovery for Onboard Railway Inspection

**Shorter title option** — Evaluating Onboard Railway Inspection at a Fixed Referral Workload

## Independent comparison of candidate directions

| Candidate | Novelty and technical depth | Empirical and reproduction strength | Scope fit and page efficiency | Rejection risk and data dependency | Disposition |
| --- | --- | --- | --- | --- | --- |
| New architecture | Transport, drift and reliability are technically detailed. Superiority evidence is weak | Full TRACK-OT++ reaches 10/81 greedy. RAIL-CARE matches RF at 28/81 and the separate gate controls give no consistent advantage. Missing prediction and camera artifacts matter | Crowds out evaluation story and fits only architecture-focused tracks | High. Needs reliably better matched performance and recoverable training artifacts | Bounded negative controls |
| Fixed-workload benchmark | Railway-specific evaluation combined with established location matching and spacing | AP ranks first/tenth at 5 m, tolerance joins top at 10 m. Six-rule matched table and full archived spatial replay | Good for condition monitoring, evaluation or transportation sensing. Efficient in five pages | Moderate to high. Novelty is integration and evidence, while nine sites on one corridor limit generalization | **Primary** |
| DR-Train integrity | Archive-level finding with independent equality checks | Strong provenance evidence, zero actual chronological crossovers and no supervised outcome | Good as data integrity contribution with space for acquisition context. Weak fit as a second main story | Underlying mechanism unresolved; no independent proof of defect or maintenance prediction | Support. Standalone paper would need richer audit context and venue fit |
| Physics-aware monitoring | Physical response at a documented corrugation wavelength | Eight favorable paired comparisons, two selected intervals, unknown flanks | Compact as a corroborating response result. Standalone detection claim needs a complete condition survey | High for detector validation; requires independent sites and valid negatives | Optional supporting note |
| Unified evaluation and reproducibility | Transparency and scoped evidence reinforce the benchmark | Strong archive lineage, with clear separation across three datasets | Can fit only by making benchmark primary and secondary datasets small | High if unified reads as three papers or as full cross-dataset validation | Use as evidence organization, with one primary claim |

## Novelty hierarchy and argument order

1. **Primary.** Define the task as a three-referral decision on shared observed railway support, with strict spatial separation and one-to-one target matching. Ask how the ordering by window AP compares under that fixed workload.
2. **Secondary empirical.** Same 25 arms in the AP/recovery join. Explain rank ten at 5 m and top-set membership at 10 m. Compare six chosen score rules within the separate matched spatial replay and show the exact tie.
3. **Supporting.** Vary tolerance, grid origin and budget. Treat each as reused geometry and outcomes. Include one simple physics baseline from the seed-matched analysis.
4. **Reproducibility.** Exact source digests, audit scripts, deterministic selection and reported matching and successful archived-prediction replay.
5. **Independent supporting evidence.** If allowed and space remains, CITEF physical contrast. DR-Train decoded-duplicate grouping belongs in the support package.

FROC already assigns value to correctly localized marks. Event/collar work handles spatial or temporal proximity. Range metrics handle overlap or local distance. Weighted interval scheduling and maximum coverage provide selection objectives and decision-focused learning connects prediction to downstream decisions. Blocked cross-validation is established. The defensible added value is their railway-specific evaluation specification and the consequences observed under a common operational benchmark. Prior work search is bounded. [Citation map](../08_References/CITATION_MAP.md)
