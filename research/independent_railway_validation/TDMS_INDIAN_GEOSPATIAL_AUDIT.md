# Indian Railway Geospatial & Government Open-Data Audit

## 1. Portal Investigation Summary

| Portal / Platform | Direct Endpoint Result | Acquisition Path Used | License | Verification Outcome |
|---|---|---|---|---|
| **Indian Railways GeoPortal (`gis.indianrailways.gov.in` / `ircep.gov.in`)** | `gis.indianrailways.gov.in` timed out (`curl_rc=6`); `ircep.gov.in` returned `200 text/html` | Acquired packaged GeoParquet (`IR_Tracks`, `IR_Track_POIs`, `IR_Stations`) via `yashveeeeeeer/india-geodata` release `infra/railways` | `CC0-1.0` | Verified (`3` Parquet files, `70.02 MB`, SHA-256 verified) |
| **PM GatiShakti NMP (`bharatmaps.gov.in` / `pmgatishakti.gov.in`)** | `pmgatishakti.gov.in` `404`; `pmgatishakti.ncog.gov.in` `rc=6`; `bharatmaps.gov.in` `rc=60` | Acquired packaged GeoParquet (`Railway_tracks`, `Railway_stations`, `Lands`, `Goods_Sheds`, `Dedicated_Freight_Corridors`) via `india-geodata` | `CC0-1.0` | Verified (`5` Parquet files, `52.38 MB`, SHA-256 verified) |
| **Survey of India (`indiamaps.gov.in` / `onlinemaps.surveyofindia.gov.in`)** | `indiamaps.gov.in` timed out (`rc=28`); `onlinemaps` returned `200 text/html` | Acquired `SOI_Railway_Tracks`, `SOI_Railway_Stations`, `SOI_Railway_Sidings`, `SOI_Metros` + `INDIAN_RAILWAYS.geojson` via `india-geodata` | `CC0-1.0` | Verified (`5` files, `42.53 MB`, SHA-256 verified) |
| **ISRO Bhuvan (`bhuvan-vec1.nrsc.gov.in`)** | WFS `GetCapabilities` returned `ServiceUnavailable: Service WFS is disabled` (`503 B` XML) | Acquired packaged `Bhuvan_Railway_bridges.parquet` via `india-geodata` | `CC0-1.0` | Verified (`1` Parquet file, `22,383` points, `1.43 MB`) |
| **Delhi Metro Transit GIS (`delhi-transit-gis-2026-11-29`)** | Direct GitHub release `200 OK` | Acquired `delhi-metro-routes/shapes/stops.geojson` + `dmrc_static_gtfs_v1.zip` (4 non-rail bus files pruned) | `CC0-1.0` / `ODbL` | Verified (`4` files, `1.55 MB`) |
| **OGD Platform India (`data.gov.in`)** | `/backend/dmspublic/v1/resources` `200 OK` (`699` hits across 32 railway queries); `s3fs-public/*.csv` `403` (interactive usage modal); `api.data.gov.in` `400` (API key missing) | Archived full raw metadata + `datagovin_railway_catalog.csv` (`167` curated maintenance/renewal/bridge/LC/speed/route-km rows) | `GODL-India` | Catalog metadata verified; raw CSV download gated by modal/API key |
| **IR Year Book 2022–23 Official Statistics** | Direct official PDF (`2.65 MB`) verified on disk | Extracted verified CTR renewals (`5,227 km`), bridges (`158,064`), LWR (`90,427.2 km`), RKM (`68,584`), CR/WR/Maharashtra totals | Public Official Doc | Extracted to `ir_yearbook_2022_23_official_infra_stats.csv` |

## 2. Coordinate Systems, Accuracy, Completeness & Infrastructure Attributes

- **Coordinate Reference System (CRS) Verification:** Source catalog metadata documents `EPSG:4326` (`WGS84`), and all verified Parquet spatial bounding boxes fall strictly inside India (`[68.82–95.82°E, 8.08–34.26°N]`). **Completeness defect noted:** none of the individual GeoParquet column schemas declare an explicit inline `crs` entry (`crs=None`), relying on the GeoParquet OGC:CRS84 default; downstream consumers must explicitly assign `EPSG:4326`.
- **Geographical Accuracy & Null/Duplicate Audit:**
  - `IR_Track_POIs.parquet` (`698,972` points) originally contained `1,009` out-of-India outlier coordinates; the Nov 2026 upstream repair restored `999` from internal `xcoord/ycoord/latitude/longitude` columns and nullified **`10` unverified geometries** (`null_geom=10` confirmed locally; `116,648` `Bridge Minor` rows also carry `valid='NO'`).
  - All other `12` GeoParquet layers have **`0` null geometries**.
  - Attribute-only subset duplication occurs legitimately where multiple track geometry polylines share section/division metadata (`GatiShakti_Railway_Lands`: `48,960` repeated attributes; `IR_Tracks`: `15,929`; `SOI_Railway_Tracks`: `3,247`).
  - `SOI_Metros.parquet` (`19` features) covers only Rajasthan, Haryana, Delhi, and West Bengal — omitting Maharashtra metros (`IR_Stations.parquet` does include `798` mainline stations in Maharashtra).
- **Track Engineering Attribute Coverage (Zero Defect Labels):**
  - `IR_Track_POIs.parquet` maps **chainage** (`distkm` `99.3%`, `distm` `99.6%`, `tmssection` `98.3%`), **zones** (`SCR`, `NR`, `SR`, `WR`, `CR`, etc.), and **engineered track singularities**: **`116,648` `Bridge Minor`** + **`28,904` `Bridge Start/End`**, **`104,378` `KM Post`**, **`87,709` `Point Xing` (switches/turnouts, `2,982` `pncno`)**, **`105,796` `Curve Start/End`**, **`50,747` `SEJ` (Switch Expansion Joints, `2,550` `sejno`)**, **`23,262` `Level Xing` (`20,111` `lcno`)**, **`13,561` `RUB_LHS`**, **`8,085` `FOB`**.
  - `GatiShakti_Railway_tracks.parquet` adds `km_from/met_from/km_to/met_to`, `gauge` (`BG/MG/NG`), `routeclass` (`A/B/C/D/Q/R/S`), and `electric`.
  - **Mandatory Boundary:** None of these geospatial datasets record rail-head cracks, corrugation, squats, wheel flats, or TRC exceedances; geographic singularity coordinates must **never** be mislabeled as track defects.

## 3. Official Track Maintenance & Network Scale (`IR Year Book 2022–23`)

- **Network:** `68,584` Route Kms (`65,977` BG = `96.20%`), `106,493` Running Track Kms, `132,310` Total Track Kms (Maharashtra: `5,875` RKM / `9,392` Running / `12,361` Total; Central Railway: `4,203` RKM; Western Railway: `6,157` RKM).
- **Renewals & Upgrades:** `5,227` Complete Track Renewal (`CTR`) km in 2022–23; `90,427.2 km` (`90.06%` of BG main line) LWR; `99.50%` PSC sleepers; `99.27%` `52kg/60kg` `>= 90 UTS` rails.
- **Assets & Recording:** `1,58,064` bridges (`711` important, `12,610` major, `1,44,743` minor); `18,477` level crossings (`11,079` interlocked); `2,21,175 track-km` recorded by TRC/ITMS during the year.
