# DR-Train maintenance-label verification

The archive’s maintenance CSV is an operator schedule. It records planned dates and times, a text location, a direction or lane, and a work description. Its seven fields contain no work-completion status, stable asset ID, rail-side coordinate or numeric chainage. The publisher describes its underlying records as weekly schedule sheets. The released materials and checked independent sources did not verify a completed work event tied to a measured track location. Absence of a matching schedule entry cannot establish a negative outcome for corrective work.

## What the checks established

| Unit | Count | Interpretation |
| --- | ---: | --- |
| Source schedule rows | 298 | Verified CSV inside rebuilt publisher archive |
| Exact seven-field rows after trimming | 180 | Repeated rows removed |
| Rows after additional case folding | 179 | One spelling-case variation |
| Distinct location strings | 75 | Text identifiers |
| Plausible non-Region 4 candidates after screening | 122 | Previously mapped text plus a new conflict screen |
| Region 4 candidates | 24 | Keyword-based; no publisher directional layout |
| Ambiguous or exceptional rows | 14 | Direction, date, tentative, postponed or other unresolved designation in the screen |
| Unresolved or out-of-scope rows | 20 | Includes nonspecific corridor or facility entries |
| Confirmed executed work events with validated track linkage | 0 | None verified for supervised use |

Both date fields parsed in all 298 source rows. Two end years fall in 2024, outside the collection period, and six records lack a parseable pair of clock times. The audit preserves these irregularities instead of silently correcting them. The four candidate classes use the 180-row trimmed exact count. They describe an evidence screen, with the 122 using the earlier heuristic crosswalk as input.

Three official historical GTFS picks corroborate in-era rail stations and demonstrate service changes, but their geography is a route/stop reference. The archived map depicts a Region 4 area while its directional survey CSVs are absent. There are 593 publisher-membership-eligible Region 4 traversals on the two vehicles. The other seven regions have 14 directional geometry CSVs. When the numeric distance column is compared with geometric path length, the observed ratios are near one in metre units. Neither that unit check nor scheduled platform proximity localizes maintenance work.

## Benchmark decision

The scheduled notices and GTFS anchors support a provenance and label-feasibility result. The completed-work forecasting target still needs a dated asset/chainage crosswalk, executed or cancelled work status, and a documented observation boundary for negatives. For example, a work completion record with a dated engineering segment, direction and physical rail side could enter the positive join after independent review. A scheduled-versus-unscheduled comparison would answer a separate documentation question.

[Publisher methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC6690915/) · [Dated PRT route audit](../DR_TRAIN_HISTORICAL_GTFS.md) · [Computed evidence](../../model_training/rail_care/evidence/dr_train_phase2_archive/maintenance_linkage_audit.json) · [Label protocol](DR_TRAIN_LABEL_PROTOCOL.md)
