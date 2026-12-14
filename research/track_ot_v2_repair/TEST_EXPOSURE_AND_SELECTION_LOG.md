# Test exposure and selection log

Historical held-out Rail-VIVID scores were visible in the parent V2 report before this repair. The follow-up uses the same corridor. Development uses the existing outer validation partition and separate training runs and sites. The two published summaries use different denominators and should be read separately.

Commit `fe26792` fixes the model ladder, the five spatial treatments, the three RF feature sets, and the greedy and exact selectors. Select a standalone temporal snapshot by mean validation AUC, then AP, across all nine fits. Among its fixed 25% and 50% mixes, select the full-greedy-budget configuration by pooled greedy then exact hits. Report its effect against the same forest and spatial treatment. Frozen selection includes consideration of 8, 16 and 32 epochs only where evaluated on all nine fits.

Before opening the retrospective archive, verify the lock and its output hashes and snapshot digests. The replay runs the candidate and the matched frozen controls once, with grids 2.5, 5 and 10 m, a 2.5 m origin shift at 5 m, and tolerances of 5, 10 and 15 m on the canonical grid. Keep the historical IEEE manuscript and V2 results intact.

[Experiment registry](EXPERIMENT_REGISTRY.csv) · [Parent exposure register](../track_ot_v2/V2_TEST_EXPOSURE_REGISTER.md)

The initial completed lock serialized a spatial suffix inside the temporal key because the string filter included both raw scoring and local mean. Before test access, commit `2911a20` restricted selection to the raw temporal arm and added a regression test. Resealing verifies all existing tables and checkpoint digests. It preserves the winning temporal snapshot, blend weight, forest and spatial policy while correcting the recorded identifier. The first lock and complete development evidence remain recoverable in commit `6c102f2`.

The corrected validation lock at `3de74d4` preceded the single retrospective replay at `362b23d`. The separate OOF fusion results at `9592187` used outer validation only. Both stages recorded source hashes, and the held-out manifest binds to the resealed lock. [Development lock](evidence/development/repair_freeze.json) · [Retrospective manifest](evidence/heldout/heldout_repair.json)
