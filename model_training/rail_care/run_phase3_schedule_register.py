"""Build a private evidence register for the canonical DR-Train weekly schedule."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from datetime import date, datetime
import hashlib
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile

from audit_dr_train_maintenance_linkage import classify_location_family, REGION4_TOKENS
from run_dr_train_canonical_numeric_qc import PINNED, read_json, write_json
from run_phase3_waveforms import check_membership

MEMBER = "track_maintenance_logs/track_logs.csv"


def schedule_register(rows):
    """Track every source ordinal and retain the reasons that block outcome use."""
    unique = defaultdict(list)
    dates_locations = defaultdict(set)
    for ordinal, row in enumerate(rows, start=1):
        clean = {name: value.strip() for name, value in row.items()}
        unique[tuple(clean.items())].append(ordinal)
        scope = (clean["Start Date"], clean["End Date"], clean["Location"].casefold())
        dates_locations[scope].add(clean["Track or lane being worked on"])

    entries = []
    for fields, ordinals in unique.items():
        row = dict(fields)
        location = row["Location"]
        track = row["Track or lane being worked on"]
        work = row["Type of Work"].casefold()
        flags = []
        start = datetime.strptime(row["Start Date"], "%m/%d/%Y").date()
        end = datetime.strptime(row["End Date"], "%m/%d/%Y").date()
        if end < start or end > date(2016, 12, 31):
            flags.append("review_calendar_dates")
        if not track:
            flags.append("missing_track")
        if len(dates_locations[(row["Start Date"], row["End Date"], location.casefold())]) > 1:
            flags.append("multiple_tracks_same_date_and_location")
        if (track == "Outbound" and "inbound track" in work) or (
            track == "Inbound" and "outbound track" in work
        ):
            flags.append("track_text_disagrees")
        for flag, phrases in (("postponed", ("postponed",)), ("tentative", ("tentative",)),
                              ("call_ahead", ("will call", "way dept. will contact"))):
            if any(phrase in work for phrase in phrases):
                flags.append(flag)
        try:
            datetime.strptime(row["Start Time"], "%I:%M %p")
            datetime.strptime(row["End Time"], "%I:%M %p")
        except ValueError:
            flags.append("incomplete_clock_fields")
        family = classify_location_family(location)
        if any(token in location.casefold() for token in REGION4_TOKENS):
            flags.append("possible_region4_without_layout")
        if family in {"yard_turnback_or_system", "non_rail_busway_facility"}:
            flags.append("nonspecific_or_out_of_scope")
        entries.append({
            "record_sha256": hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            "source_data_row_ordinals": ordinals,
            "location_family": family,
            "status": "ambiguous" if flags else "unverifiable",
            "additional_blockers": flags,
            "shared_blockers": ["execution_unverified", "historical_asset_link_unverified", "followup_unknown"],
            "eligible_positive": False,
            "eligible_negative": False,
        })
    return entries


def run(args):
    if args.private_output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Private row evidence belongs outside the worktree")
    _, provenance = check_membership(args.archive, args.manifest, args.qc_private)
    original = read_json(PINNED / "maintenance_linkage_audit.json")
    with ZipFile(args.archive) as archive:
        data = archive.read(MEMBER)
    source_hash = hashlib.sha256(data).hexdigest()
    if source_hash != original["inputs"]["track_logs_csv_sha256"]:
        raise ValueError("Canonical schedule differs from prior evidence")
    rows = list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))
    entries = schedule_register(rows)
    expected = original["tally_reconciliation"]
    if (len(rows), len(entries)) != (expected["raw_csv_rows"], expected["exact_stripped_unique_rows"]):
        raise ValueError("Schedule record counts disagree with the Phase II audit")
    write_json(args.private_output, {"source_member": MEMBER, "source_sha256": source_hash, "records": entries})
    write_json(args.output, {
        "source_member": MEMBER, "source_sha256": source_hash, "source_phase2_commit": provenance["source_phase2_commit"],
        "raw_rows": len(rows), "distinct_schedule_records": len(entries),
        "status_counts": dict(Counter(x["status"] for x in entries)),
        "nonexclusive_additional_blockers": dict(Counter(flag for x in entries for flag in x["additional_blockers"])),
        "eligible_completed_work_rows": 0, "eligible_negative_windows": 0,
        "external_document_disposition": "One corroborated Beechview project with no verified measurement join.",
        "scope": "Distinct scheduled records. Additional blockers may overlap. No outcomes inferred.",
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("archive", "manifest", "qc-private", "private-output", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    run(parser.parse_args())
