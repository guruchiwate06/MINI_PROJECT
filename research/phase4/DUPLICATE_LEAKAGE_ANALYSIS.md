# Duplicate crossing and label-free sensitivity

**`COMPLETE_POSITIVE_RESULT`** for crossing risk under randomized policies. With 500 seeded draws and roughly 20% test groups, average cross-partition pairs were 11.19 for random records, 11.22 for published calendar dates and 11.08 for vehicle/date/sequence. The corresponding empirical p05/median/p95 counts were 7/11/16, 0/0/34 and 0/11/23. Date-based grouping had clustered risk, with 34 possible crossings together. Grouping acquisition keys joined through decoded-content components, or excluding all 70 implicated traversals, yielded zero known crossings. Joining reduced 692 acquisition groups to 688 components. [Aggregate](evidence/duplicate_leakage.json)

**`COMPLETE_NEGATIVE_RESULT`** for crossing in the actual Phase III chronological split. It split zero of the 35 known pairs. All 70 were on the training side. Retaining these records increased the common training reference from 3,941 to 4,011 records. On the same 956 clean eligible evaluation records across 11 nominal dates, isolation forest showed the largest shift (Spearman ρ 0.9693, top-decile overlap 0.9375). The remaining comparisons were approximately 0.9993–0.99996 by rank and 0.9896–1 by top-decile overlap. These are unlabeled score sensitivities. [Replay](../../model_training/rail_care/run_phase4_duplicate_leakage.py)

![Cross-partition duplicate counts](figures/duplicate_crossings.png)

Randomized draws describe each split policy under the recorded generator. They neither add independent physical sites nor estimate supervised optimism. A new split should bind connected components before chronology checks, isolate uncertain dates and publish remaining recipient-partition conflicts.
