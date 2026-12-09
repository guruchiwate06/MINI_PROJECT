"""Audit named light-rail station anchors using date-effective PRT GTFS picks."""

from argparse import ArgumentParser
import csv
from datetime import date, timedelta
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile


CATALOG = "https://data.wprdc.org/en/dataset/gtfs-archive"
SCHEDULE = "https://data.wprdc.org/datastore/dump/3f789a37-d02b-4f2e-9212-3b824fb06678"
ARCHIVE = "https://data.wprdc.org/dataset/d0175115-c16b-48a0-b2cc-ca967b23bd40/resource"
FEEDS = (
    ("1311", "gtfs_1311_20131024_hastusclever.zip", 6393406, "74a9c1be-8ee3-4099-b706-f1a497222b9e",
     "2013-11-24", "2014-03-16"),
    ("1506", "gtfs_1506_20150518_hastusclever.zip", 6169832, "d95ab8cd-0509-419d-97cb-f43b62fb7e03",
     "2015-06-14", "2015-09-06"),
    ("1603", "gtfs_1603_20160329_hastusclever.zip", 6305958, "14fa6900-9c53-44cd-b545-f9b304c4bde5",
     "2016-03-27", "2016-06-19"),
)
SHA256 = {
    "1311": "9c27f2ddf0139d58ba215da6f357356694fec65cd677e365b2de63851cde39a4",
    "1506": "c8f66cdfbedbf2edf892cdd31434da54e4b468c86f195dda4cccb3d64b7ef8a8",
    "1603": "3d3e8815ba855890cce3218962fbf7d8ea7cb2c847cc176d24bd2d72f4319a42",
}
ANCHORS = {"99974": "Dawn", "99973": "Dawn", "99970": "Dormont Junction", "99969": "Dormont Junction"}
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def records(package, name):
    with package.open(name) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def dates_by_service(package, start, end, service_ids):
    dates = {i: set() for i in service_ids}
    for calendar in records(package, "calendar.txt"):
        keep = dates.get(calendar["service_id"])
        if keep is None:
            continue
        first = max(start, date.fromisoformat(calendar["start_date"]))
        last = min(end, date.fromisoformat(calendar["end_date"]) + timedelta(days=1))
        for n in range((last - first).days):
            day = first + timedelta(days=n)
            if calendar[WEEKDAYS[day.weekday()]] == "1":
                keep.add(day)
    for exception in records(package, "calendar_dates.txt"):
        keep = dates.get(exception["service_id"])
        if keep is None:
            continue
        day = date.fromisoformat(exception["date"])
        if start <= day < end:
            if exception["exception_type"] == "1":
                keep.add(day)
            elif exception["exception_type"] == "2":
                keep.discard(day)
            else:
                raise ValueError("Unexpected GTFS service exception")
    return dates


def audit(package, pick, start, end):
    rails = {row["route_id"]: row["route_short_name"] for row in records(package, "routes.txt")
             if row["route_type"] == "1"}
    if not {"RED", "BLLB", "BLSV"}.issubset(rails.values()):
        raise ValueError(f"Expected documented period-specific Pittsburgh rail routes in {pick}")
    trips = {row["trip_id"]: (rails[row["route_id"]], row["service_id"])
             for row in records(package, "trips.txt") if row["route_id"] in rails}
    anchor_stops = {row["stop_id"]: row for row in records(package, "stops.txt") if row["stop_code"] in ANCHORS}
    serving = {stop_id: set() for stop_id in anchor_stops}
    for stop in records(package, "stop_times.txt"):
        if stop["stop_id"] in serving and stop["trip_id"] in trips:
            serving[stop["stop_id"]].add(trips[stop["trip_id"]])
    active = dates_by_service(package, start, end, {service for uses in serving.values() for _, service in uses})
    results = []
    for stop_id, stop in anchor_stops.items():
        active_routes = sorted({route for route, service in serving[stop_id] if active[service]})
        days = {d for _, service in serving[stop_id] for d in active[service]}
        results.append(dict(pick=pick, pick_start=start.isoformat(), pick_end_exclusive=end.isoformat(),
                            label=ANCHORS[stop["stop_code"]], stop_code=stop["stop_code"], stop_id=stop_id,
                            rail_routes="|".join(active_routes), days_active=len(days),
                            first_rail_service=min(days).isoformat() if days else "",
                            last_rail_service=max(days).isoformat() if days else ""))
    if set(row["stop_code"] for row in results if row["days_active"] > 0) != ANCHORS.keys():
        raise ValueError(f"Expected station anchors with actual period rail service in {pick}")
    return sorted(results, key=lambda row: (row["stop_code"], row["stop_id"]))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(data, output):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    rows, sources = [], {}
    for pick, filename, size, resource, start, end in FEEDS:
        path = data / filename
        if path.stat().st_size != size or digest(path) != SHA256[pick]:
            raise ValueError(f"Publisher resource size or pinned SHA-256 mismatch for {pick}")
        with ZipFile(path) as package:
            if package.testzip() is not None:
                raise ValueError(f"Invalid input ZIP for {pick}")
            rows.extend(audit(package, pick, date.fromisoformat(start), date.fromisoformat(end)))
        sources[pick] = dict(official_url=f"{ARCHIVE}/{resource}/download/{filename}",
                             file_sha256=SHA256[pick], bytes=size, period=[start, end])
    output.mkdir(parents=True)
    csv_path = output / "dated_station_anchors.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    protocol = dict(catalog=CATALOG, period_calendar=SCHEDULE, official_feeds=sources,
                    threshold_scope="Named station and active scheduled light-rail service",
                    inputs="Exact platform stop codes, rail routes, trips, stop times and date calendars.",
                    limit="Schedule confirmation only. Track-specific maintenance intervals, region assignments and labels remain outside this audit.",
                    source_sha256=digest(Path(__file__)), outputs={csv_path.name: digest(csv_path)})
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
