# DR-Train split and deduplication audit

Among 17,959 local sensor files, 15,958 matched the listed vehicle, 1,998 matched the other publisher vehicle and three were unrecognized. Verify publisher identity through member name, decompressed size and CRC and group duplicates by content digest and linked traversal metadata. Quarantine unresolved files and 46 malformed or flagged groups.

The archived B02 cutoff leaves all 254 duplicate traversals after training, 47 in the temporal purge and 207 in test. There is zero training exposure to the proposed duplicate treatment, so that contrast cannot estimate a training effect. A future split can compare alternate duplicate weighting under common corrected test support, a fixed cutoff and grouped passes. Moving the old cutoff changes the question.

Purge a forecast horizon at forward-time boundaries, and keep related work episodes, runs and duplicate groups within splits. Reserve complete route sections and evaluate vehicle holdout separately where sensor semantics permit. Report unique episodes and traversals, both class counts and exclusion reasons for every stratum. Defer single-class discrimination measurements.

[Archived exact bin counts and provenance](../DATASET_PROVENANCE_REPORT.md) · [Historical station feeds](../DR_TRAIN_HISTORICAL_GTFS.md)
