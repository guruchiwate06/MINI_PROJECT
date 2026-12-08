"""Build a read-only DR-Train file registry and a traversal provenance manifest."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import zlib

from dr_train_canonical_inventory import PublisherZip, archive_index, check_local_archive
from dr_train_inventory import ACC, GPS, RECORD, VEHICLES, local_members


def hashes(path):
    sha256 = hashlib.sha256()
    crc32, size = 0, 0
    with path.open("rb") as data:
        while chunk := data.read(1024 * 1024):
            sha256.update(chunk)
            crc32 = zlib.crc32(chunk, crc32)
            size += len(chunk)
    return size, crc32, sha256.hexdigest()


def build_registry(root, index):
    by_filename = defaultdict(list)
    for (vehicle, folder, name), info in index.items():
        by_filename[(folder, name)].append((vehicle, info.file_size, info.CRC))
    for folder_vehicle, folder, name in local_members(root):
        relative = Path(folder_vehicle, folder, name)
        size, crc, sha256 = hashes(root / relative)
        parser = ACC if folder == "accelerometer_data" else GPS
        fields = parser.fullmatch(name)
        canonical = [vehicle for vehicle, length, checksum in by_filename[(folder, name)]
                     if (length, checksum) == (size, crc)]
        vehicle = canonical[0] if fields and len(canonical) == 1 else ""
        if not fields:
            status = "unrecognized_member"
        elif len(canonical) > 1:
            status = "ambiguous_publisher_vehicle"
        elif not canonical:
            status = "publisher_name_or_crc_mismatch"
        else:
            status = "listed_vehicle" if vehicle == folder_vehicle else "other_publisher_vehicle"
        yield dict(
            local_relative_path=relative.as_posix(), local_vehicle=folder_vehicle, canonical_vehicle=vehicle,
            sensor=folder, channel=int(fields[7]) if fields and folder == "accelerometer_data" else "",
            traversal="|".join(fields.groups()[1:6]) if fields else "",
            bytes=size, crc32=f"{crc:08x}", sha256=sha256, status=status,
        )


def traversal_manifest(registry):
    by_pass = defaultdict(list)
    by_digest = defaultdict(set)
    for row in registry:
        if row["canonical_vehicle"]:
            key = row["canonical_vehicle"], row["traversal"]
            by_pass[key].append(row)
            if row["sensor"] == "accelerometer_data":
                by_digest[row["sha256"]].add(key)
    unresolved = {key for keys in by_digest.values() if len(keys) > 1 for key in keys}
    for (vehicle, traversal), rows in sorted(by_pass.items()):
        sensors = defaultdict(dict)
        for row in sorted(rows, key=lambda r: (r["local_vehicle"] != vehicle, r["local_relative_path"])):
            # Collapse identical copies, preferring the expected canonical folder when present.
            sensors[row["sensor"], row["channel"]].setdefault(row["sha256"], row["local_relative_path"])
        expected = range(1, VEHICLES[vehicle] + 1)
        channels = {ch: sensors["accelerometer_data", ch] for ch in expected}
        gps = sensors["gps_data", ""]
        blockers = []
        if any(not candidates for candidates in channels.values()):
            blockers.append("missing_expected_channel")
        if any(len(candidates) > 1 for candidates in channels.values()):
            blockers.append("conflicting_channel_members")
        if any(sensor == "accelerometer_data" and ch not in expected for sensor, ch in sensors):
            blockers.append("unexpected_canonical_channel")
        if not gps:
            blockers.append("no_publisher_matched_gps")
        if len(gps) > 1:
            blockers.append("conflicting_gps_members")
        if (vehicle, traversal) in unresolved:
            blockers.append("payload_shared_across_distinct_traversals")
        date, seq_a, seq_b, region, direction = traversal.split("|")
        yield dict(
            canonical_vehicle=vehicle, date=date, seq_a=seq_a, seq_b=seq_b, region=int(region),
            direction=int(direction), provenance_status="review" if blockers else "candidate",
            blockers=blockers, maintenance_crosswalk_review=int(region) == 4,
            accelerometer_files={ch: next(iter(paths.values())) for ch, paths in channels.items() if len(paths) == 1},
            gps_file=next(iter(gps.values())) if len(gps) == 1 else None,
        )


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root, archive, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if archive:
        check_local_archive(archive)
        index = archive_index(archive)
        archive_mode = "full archive checksum verified"
    else:
        with PublisherZip() as source:
            index = archive_index(source)
        archive_mode = "publisher ZIP directory; compressed payloads not fetched"
    registry = list(build_registry(root, index))
    if not registry:
        raise ValueError("No DR-Train files enumerated")
    manifest = list(traversal_manifest(registry))
    output.mkdir(parents=True)
    write_rows(output / "file_registry.csv", registry)
    with (output / "traversal_manifest.jsonl").open("x", encoding="utf-8") as out:
        for row in manifest:
            out.write(json.dumps(row) + "\n")
    report = dict(
        publisher=RECORD, archive_verification=archive_mode,
        local_match_rule="filename, uncompressed size and ZIP CRC32; local SHA-256 used for byte deduplication",
        waveform_validation="pending", gps_content_validation="pending", crosswalk_validation="pending",
        files_by_status=dict(Counter(row["status"] for row in registry)),
        vehicles={vehicle: dict(
            traversals=sum(row["canonical_vehicle"] == vehicle for row in manifest),
            candidates=sum(row["canonical_vehicle"] == vehicle and row["provenance_status"] == "candidate" for row in manifest),
            blockers=dict(Counter(blocker for row in manifest if row["canonical_vehicle"] == vehicle
                                  for blocker in row["blockers"])),
        ) for vehicle in VEHICLES},
        local_artifact_sha256={name: hashes(output / name)[2]
                              for name in ("file_registry.csv", "traversal_manifest.jsonl")},
    )
    with (output / "summary.json").open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(f"Registered {len(registry)} local files and listed {len(manifest)} publisher-matched traversals")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.archive, args.output)
