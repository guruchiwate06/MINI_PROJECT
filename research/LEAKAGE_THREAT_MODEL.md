# Leakage threat model

| Boundary | Failure mechanism | Safeguard or limit |
| --- | --- | --- |
| Raw time and windows | Overlapping 0.5 s windows or byte-identical sources cross partitions | Audit source identity and raw sample interval groups within each fold. |
| Cameras | Same frame in train and test, duplicate source images, or a cone indicates surveyed location | Audit frame manifests and cross-run duplicates. Train on eligible imagery. Require independent mask QC before interpreting any geometric crop as removal. |
| Chainage | Coordinates, sector IDs, site-adjacent label buffers, global reference and modeled availability encode location | Keep coordinates out of the score model and site labels out of referral selection. Audit separation, measure a location-only negative control, and document the whole-corridor reference and known support limitations. |
| Normalization and scoring | Data-dependent normalization, calibration, or weights consume test summaries | Freeze fit inputs, report missing training identity where applicable, and pin posterior and metric artifacts. |
| Chronology | Later choice of architecture, workload, tolerance, or grid uses earlier held-out evidence | Label the entire existing corridor retrospective. Register an untouched prospective partition before results. |
| Acquisition | Three-pass intersection is known for an apparent one-pass comparison | Report an observation-matched replay. An online validation needs an a priori route mask and prefix-only policies. |
| DR-Train | Cross-vehicle duplicates, ambiguous locations, repair episode overlap and future maintenance features change targets and training eligibility | Reconcile against publisher inventories, use validated date-effective geometry, group episodes, and enforce feature as-of dates and a purge. |

See the [independent archived-evidence audit](LEAKAGE_AUDIT.md) for verified checks and residual risks.
