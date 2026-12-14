"""Audit the whole publisher DR-Train cohort after its checksum verifier passes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from dr_train_canonical_inventory import ARCHIVE_BYTES, ARCHIVE_MD5, archive_index, summarize_index
from dr_train_inventory import ACC, GPS, RECORD, VEHICLES


def pass_key(vehicle, match):
    date, seq_a, seq_b, region, direction = match.groups()[1:6]
    return vehicle, date, seq_a, seq_b, int(region), int(direction)


def publisher_passes(index):
    channels, gps = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for (vehicle, folder, filename), member in index.items():
        if folder == "gps_data":
            gps[pass_key(vehicle, GPS.fullmatch(filename))].append(member.filename)
        else:
            fields = ACC.fullmatch(filename)
            channels[pass_key(vehicle, fields)][int(fields[7])].append(member.filename)
    results = []
    for key in sorted(channels.keys() | gps.keys()):
        vehicle, date, seq_a, seq_b, region, direction = key
        expected = set(range(1, VEHICLES[vehicle] + 1))
        waveforms, fixes = channels[key], gps[key]
        blockers = []
        if expected - waveforms.keys():
            blockers.append("missing_channel")
        if waveforms.keys() - expected:
            blockers.append("unexpected_channel")
        if any(len(files) != 1 for files in waveforms.values()):
            blockers.append("ambiguous_channel")
        if not fixes:
            blockers.append("missing_gps")
        elif len(fixes) != 1:
            blockers.append("ambiguous_gps")
        results.append(dict(canonical_vehicle=vehicle, date=date, seq_a=seq_a, seq_b=seq_b,
                            region=region, direction=direction, blockers=blockers,
                            accelerometer_files={number: files[0] for number, files in waveforms.items() if len(files) == 1},
                            gps_file=fixes[0] if len(fixes) == 1 else None))
    return results


def count(rows):
    return dict(passes=len(rows), eligible_archive_membership=sum(not row["blockers"] for row in rows),
                blockers=dict(Counter(reason for row in rows for reason in row["blockers"])))


def reconcile(archive, inventory, output, manifest):
    if output.exists() or manifest.exists():
        raise FileExistsError("Choose fresh output and manifest destinations")
    verified = json.loads(inventory.read_text(encoding="utf-8"))
    if (verified.get("publisher_record") != RECORD or verified.get("archive_bytes") != ARCHIVE_BYTES
            or verified.get("publisher_md5") != ARCHIVE_MD5
            or verified.get("mode") != "full archive size and publisher MD5 verified"):
        raise ValueError("An existing completed publisher archive verification is required")
    start = archive.stat()
    if start.st_size != ARCHIVE_BYTES:
        raise ValueError("Archive length differs from the published size")
    index = archive_index(archive)
    observed = summarize_index(index)
    if any(json.loads(json.dumps(value)) != verified.get(key) for key, value in observed.items()):
        raise ValueError("Local ZIP inventory differs from the verified inventory")
    passes = publisher_passes(index)
    end = archive.stat()
    if (start.st_size, start.st_mtime_ns) != (end.st_size, end.st_mtime_ns):
        raise ValueError("Archive changed during the inventory read")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8", newline="\n") as handle:
        for row in passes:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    groups = defaultdict(list)
    for row in passes:
        groups[row["canonical_vehicle"], row["region"]].append(row)
    report = dict(
        publisher_record=RECORD, archive_bytes=ARCHIVE_BYTES, publisher_md5=ARCHIVE_MD5,
        prior_verified_inventory_sha256=hashlib.sha256(inventory.read_bytes()).hexdigest(),
        local_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        source_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        identity="Vehicle, date, two published sequence fields, region and direction. File serial excluded.",
        scope="Central-directory membership only. No numeric validation, physical alignment or labels inferred.",
        overall=count(passes),
        vehicles={vehicle: count([row for row in passes if row["canonical_vehicle"] == vehicle]) for vehicle in VEHICLES},
        regions=[dict(vehicle=vehicle, region=region, **count(rows))
                 for (vehicle, region), rows in sorted(groups.items())],
    )
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--verified-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Aggregate result for release")
    parser.add_argument("--manifest", type=Path, required=True, help="Private local member manifest for numeric QC")
    args = parser.parse_args()
    reconcile(args.archive, args.verified_inventory, args.output, args.manifest)
