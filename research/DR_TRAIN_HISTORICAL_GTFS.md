# DR-Train historical route and station crosswalk sources

The Pittsburgh Regional Transit (PRT) static GTFS archive includes dated service picks covering the full nominal 2013–2016 DR-Train collection era. The archive provides service-dated station anchors and route patterns, with a separate PRT table giving pick boundaries. It cannot establish rail defects, maintenance work locations, track condition, or line-specific operating geometry with survey accuracy. PRT is the data provider and WPRDC is the distributor. CKAN lists the archive and pick lookup as Creative Commons Attribution (`cc-by`). Attribute PRT and WPRDC with the resource date and retain each ZIP's source URL and computed SHA-256. [PRT archive](https://data.wprdc.org/en/dataset/gtfs-archive) · [Archive resource metadata](https://data.wprdc.org/api/3/action/package_show?id=gtfs-archive) · [PRT pick lookup](https://data.wprdc.org/dataset/prt-schedule-period-lookup) · [DR-Train descriptor](https://pmc.ncbi.nlm.nih.gov/articles/PMC6690915/)

## Schedule picks and files

PRT's pick dates are read as start-inclusive and end-exclusive because contiguous picks share a boundary date. The sampled rail `calendar.txt` rows end the preceding day. Across the inventory below the nominal picks are continuous from November 18, 2012 to March 19, 2017, with individual trip calendars and date exceptions still relevant for a particular traversal. The 2012 pick covers early 2013, and the resource with file vintage January 2017 covers the final 2016 pick. A ZIP filename date is its file vintage, which may differ from the pick start. Where several releases cover one pick, retain all differences found in calendar, stop, route and shape records and flag conflicts. The archive technical documentation identifies HastusClever as authoritative for this era where available. Pick 1303 is Hastus-only. [Official date rows](https://data.wprdc.org/datastore/dump/3f789a37-d02b-4f2e-9212-3b824fb06678) · [PRT archive technical documentation](https://data.wprdc.org/dataset/gtfs-archive/resource/b07e2fd6-95fa-4310-93b5-4b89fabc9c49)

| Pick | Start | End (exclusive) | Candidate archive ZIP | CKAN bytes |
| --- | --- | --- | --- | ---: |
| 1211 | 2012-11-18 | 2013-03-17 | `gtfs_1211_20121025_hastusclever.zip` | 6,219,893 |
| 1303 | 2013-03-17 | 2013-06-16 | `gtfs_1303_20130208_hastus.zip` | 6,253,017 |
| 1306 | 2013-06-16 | 2013-09-01 | `gtfs_1306_20130604_hastusclever.zip` | 6,256,086 |
| 1309 | 2013-09-01 | 2013-11-24 | `gtfs_1309_20130826_hastusclever.zip` | 6,344,886 |
| 1311 | 2013-11-24 | 2014-03-16 | `gtfs_1311_20131024_hastusclever.zip` | 6,393,406 |
| 1403 | 2014-03-16 | 2014-06-15 | `gtfs_1403_20140402_hastusclever.zip` | 6,350,625 |
| 1406 | 2014-06-15 | 2014-08-31 | `gtfs_1406_20140703_hastusclever.zip` | 6,075,293 |
| 1409 | 2014-08-31 | 2014-11-23 | `gtfs_1409_20141029_hastusclever.zip` | 6,147,514 |
| 1411 | 2014-11-23 | 2015-03-15 | `gtfs_1411_20141112_hastusclever.zip` | 6,251,804 |
| 1503 | 2015-03-15 | 2015-06-14 | `gtfs_1503_20150219_hastusclever.zip` | 6,126,305 |
| 1506 | 2015-06-14 | 2015-09-06 | `gtfs_1506_20150518_hastusclever.zip` | 6,169,832 |
| 1509 | 2015-09-06 | 2015-11-22 | `gtfs_1509_20150903_hastusclever.zip` | 6,284,436 |
| 1511 | 2015-11-22 | 2016-03-27 | `gtfs_1511_20151029_hastusclever.zip` | 6,281,446 |
| 1603 | 2016-03-27 | 2016-06-19 | `gtfs_1603_20160329_hastusclever.zip` | 6,305,958 |
| 1606 | 2016-06-19 | 2016-09-25 | `gtfs_1606_20160726_hastusclever.zip` | 6,611,995 |
| 1609 | 2016-09-25 | 2016-11-20 | `gtfs_1609_20160825_hastusclever.zip` | 6,345,469 |
| 1611 | 2016-11-20 | 2017-03-19 | `gtfs_1611_20170113_hastusclever.zip` | 6,495,488 |

For exact download links, match the ZIP basename against `result.resources[].url` in the archive metadata. Seven other published ZIP vintages cover these same picks and should remain available when investigating ambiguity. They include the second 1303 Hastus vintage `gtfs_1303_20130520_hastus.zip`. Service days across the three checked feeds were assessed from their actual ZIP contents. Other table entries come from the publisher's resource and pick inventories.

## Three byte-checked samples

| Publisher download | Bytes | Computed SHA-256 | Rail trip calendar span (inclusive) |
| --- | ---: | --- | --- |
| [gtfs_1311_20131024_hastusclever.zip](https://data.wprdc.org/dataset/d0175115-c16b-48a0-b2cc-ca967b23bd40/resource/74a9c1be-8ee3-4099-b706-f1a497222b9e/download/gtfs_1311_20131024_hastusclever.zip) | 6,393,406 | `9c27f2ddf0139d58ba215da6f357356694fec65cd677e365b2de63851cde39a4` | 2013-11-24 to 2014-03-15 |
| [gtfs_1506_20150518_hastusclever.zip](https://data.wprdc.org/dataset/d0175115-c16b-48a0-b2cc-ca967b23bd40/resource/d95ab8cd-0509-419d-97cb-f43b62fb7e03/download/gtfs_1506_20150518_hastusclever.zip) | 6,169,832 | `c8f66cdfbedbf2edf892cdd31434da54e4b468c86f195dda4cccb3d64b7ef8a8` | 2015-06-14 to 2015-09-05 |
| [gtfs_1603_20160329_hastusclever.zip](https://data.wprdc.org/dataset/d0175115-c16b-48a0-b2cc-ca967b23bd40/resource/14fa6900-9c53-44cd-b545-f9b304c4bde5/download/gtfs_1603_20160329_hastusclever.zip) | 6,305,958 | `3d3e8815ba855890cce3218962fbf7d8ea7cb2c847cc176d24bd2d72f4319a42` | 2016-03-27 to 2016-06-18 |

All three contain `agency.txt`, `calendar.txt`, `calendar_dates.txt`, `routes.txt`, `trips.txt`, `stop_times.txt`, `stops.txt` and `shapes.txt`. Pittsburgh rail lines use `route_type=1` in these vintage feeds. `route_type=3` is bus and `route_type=7` is incline in the samples. The 1311, 1506 and 1603 feeds have 1,171, 1,229 and 1,341 rail trips and 11, 9 and 11 rail-referenced shape IDs respectively. The archived rail short names include `RED`, `BLLB` (Library via Overbrook) and `BLSV` (South Hills Village via Overbrook). `SL` (Subway Local) appears in 1311 and `SPCL` (Castle Shannon–Potomac Shuttle) appears in 1603.

The `stop_times` joins show Dawn rail stops `X13990` and `X13995` (stop codes 99974 and 99973) on RED direction IDs 1 and 0 in all three samples. The similarly named South Busway Dawn stops are excluded by rail trip membership. Dormont Junction stops `X14010` and `X14015` (codes 99970 and 99969) appear on RED in 1311 and 1506. They appear on SPCL in 1603. This is direct evidence that a date-aware match can differ from a route-name lookup using another era. These statements summarize scheduled service anywhere within each verified pick. Apply calendars and exceptions when scoring the service date of a particular run.

## Date-aware station mapping

1. Convert each decoded DR-Train observation timestamp to the verified agency service day in `America/New_York`. Validate the source time zone first and consider previous-service-day trips whose GTFS times exceed 24:00. Join to `pickStart <= service_day < pickEnd` and check the archive vintage and its calendar range.
2. Apply `calendar.txt` weekday and inclusive date rules for the trip's `service_id`. Add and remove service using `calendar_dates.txt` exception types 1 and 2. Carry any sampled run date with ambiguous or absent pick/service applicability to review.
3. Join active `trips` to in-era rail `routes` and directional `stop_times`, then to `stops` and the trip's `shapes`. Confirm route line and mode in each vintage. Compare `stop_code`, `stop_id`, stop name and date. Pre-2016 relationships can change and Hastus-family feeds can include non-service timepoints, so check pickup/drop-off flags where present. Infer direction against ordered stops and observed travel rather than treating GTFS `direction_id` as physical north/south.
4. Compare the resulting station anchors with eligible DR-Train GPS and existing in-era track references on unambiguous segments. Record the service date, pick, ZIP hash, matched stop and shape identifiers, direction, coordinate separation and uncertainty for each crosswalk decision. Leave ambiguous matches unresolved, particularly where branches or parallel roads run close together.

These `shapes.txt` files expose route polylines via latitude, longitude, and ordered vertex sequence. They lack measured chainage fields. A projected along-shape distance can help investigate approximate route topology and curve locations, but engineering mileage, curvature, curve IDs, rail side, switches, turnouts, track centerlines and condition require separate in-era track or survey evidence. The archive contains no maintenance work inventory. No DR-Train maintenance labels, per-site survey target status, training cohort or external-validation outcome arise from this audit. [GTFS Schedule specification](https://gtfs.org/documentation/schedule/reference/)
