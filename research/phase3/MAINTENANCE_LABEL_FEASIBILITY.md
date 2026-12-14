# Maintenance-label feasibility

**NO-GO · BLOCKED_DATA.** Phase III found an independently confirmed capital rail replacement in Beechview. Zero completed interventions have a verified join to measured track at the required resolution. Zero negative follow-up windows have verified coverage.

The canonical schedule audit at `0ee694ec8c78b197fceddf8a0b1a9c82292341b6` verified 298 source rows, 180 distinct trimmed seven-field rows and 75 locations. Each of the 180 entries is ineligible for a completed-work label from this source. [Phase II audit](../phase2/DR_TRAIN_MAINTENANCE_VERIFICATION.md)

| Prior mapping disposition | Distinct rows | Missing evidence |
| --- | ---: | --- |
| Plausible non-Region-4 text crosswalk | 122 | Execution, completion dates and historical measured-track links |
| Region 4 text candidates | 24 | Execution and publisher directional survey |
| Ambiguous or internally exceptional | 14 | Date, location, direction or tentative/postponed status |
| Unresolved or outside measured scope | 20 | Measured-track linkage |
| Qualified positive labels | 0 | Completed corrective work and validated as-of linkage |
| Qualified negative windows | 0 | Complete search of the registered follow-up window |

The Port Authority's January award covers Broadway Avenue and a separate area near the Mt. Washington Transit Tunnel. July minutes record progress. The September 23 minutes explicitly confirm completion of the Broadway Avenue replacement, and the September 25 timetable confirms resumed regular service. These records independently establish one completed Beechview project at corridor scale. Precise boundaries, track identity, rail side and execution date by section remain unresolved. The tunnel award is a separate lead. [Evidence register](MAINTENANCE_EVIDENCE_REGISTER.md)

The checked public documents include board records, the timetable, a capital budget and dated PRT route feeds. The Denise–Glenbury classification study provides a better lead for obtaining in-era records. It maps descriptive locations and assigns some no-maintenance cases from the absence of subsequent reports. Request the Region 5 work orders and completeness statement for the published 2014–2015 windows first. [Prior study](https://doi.org/10.1007/s40534-025-00380-w) · [PRT records source](https://www.rideprt.org/contact/contact-us2/right-to-know/)

[Draft data request](AUTHOR_OPERATOR_DATA_REQUEST.md) · [Conditional benchmark](SUPERVISED_BENCHMARK_PROTOCOL.md)

## Recording coverage around the Beechview reopening

The accepted canonical keys range from November 21, 2013 to May 19, 2016. The selected source provides zero Level 1 recordings on or after the September 25 reopening. The date-bin screen uses the March 27 closure boundary and the September 25 reopening. Counts refer to available traversals in the scope, without attribution to the project footprint. There are 573 Region 4 recordings before closure and 14 during the closure interval. Whole-region pre/post analysis of this intervention stops at the observed coverage gate, independent of the missing geometry.

| Vehicle and scope | Before 27 March 2016 | 27 March–24 September | From 25 September |
| --- | ---: | ---: | ---: |
| LRV4306, all regions | 4,688 | 279 | 0 |
| LRV4313, all regions | 906 | 367 | 0 |
| LRV4306, Region 4 | 515 | 9 | 0 |
| LRV4313, Region 4 | 58 | 5 | 0 |

[Coverage aggregate](evidence/beechview_coverage.json) · [Coverage runner](../../model_training/rail_care/run_phase3_beechview_coverage.py) · [Service dates](MAINTENANCE_EVIDENCE_REGISTER.md)
