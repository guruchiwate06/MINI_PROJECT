"""Inventory the on-disk DR-Train files and optionally compare a canonical ZIP."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

# Vehicle-specific channel counts and archive provenance are documented by the publisher.
RECORD = "https://zenodo.org/records/5816232"
VEHICLES = {"LRV4306": 5, "LRV4313": 8}
FOLDERS = ("accelerometer_data", "gps_data")
IDENTITY = r"(\d+)_(\d{8})_(\d+)_(\d+)_(\d+)_(\d+)"
ACC = re.compile(IDENTITY + r"_(\d+)\.mat", re.IGNORECASE)
GPS = re.compile(IDENTITY + r"gps\.mat", re.IGNORECASE)


def scan(files):
    keys = Counter()
    channels = defaultdict(set)
    gps = set()
    ignored = Counter()
    for vehicle, folder, name in files:
        match = (ACC if folder == "accelerometer_data" else GPS).fullmatch(name)
        if match is None:
            ignored[(vehicle, folder)] += 1
            continue
        # The leading serial identifies a file. Match GPS and channels by traversal fields.
        key = (vehicle, *match.groups()[1:6])
        keys[(vehicle, folder, *match.groups())] += 1
        if folder == "accelerometer_data":
            channels[key].add(int(match[7]))
        else:
            gps.add(key)
    return keys, channels, gps, ignored


def local_members(root):
    for vehicle in VEHICLES:
        for folder in FOLDERS:
            directory = root / vehicle / folder
            if not directory.is_dir():
                raise FileNotFoundError(f"Missing expected DR-Train directory: {directory}")
            for path in directory.iterdir():
                if path.is_file():
                    yield vehicle, folder, path.name


def zip_members(archive):
    with ZipFile(archive) as source:
        for entry in source.infolist():
            if not entry.is_dir():
                parts = PurePosixPath(entry.filename.replace("\\", "/")).parts
                if len(parts) >= 3 and parts[-3] in VEHICLES and parts[-2] in FOLDERS:
                    yield parts[-3:]


def summarize(counts, channels, gps, ignored):
    summaries = []
    for vehicle, expected in VEHICLES.items():
        known = set(range(1, expected + 1))
        passes = {key: observed for key, observed in channels.items() if key[0] == vehicle}
        vehicle_gps = {key for key in gps if key[0] == vehicle}
        summary = dict(
            vehicle=vehicle,
            expected_channels=expected,
            accelerometer_files=sum(n for key, n in counts.items() if key[:2] == (vehicle, FOLDERS[0])),
            gps_files=sum(n for key, n in counts.items() if key[:2] == (vehicle, FOLDERS[1])),
            passes=len(passes),
            complete_channel_passes=sum(known <= observed for observed in passes.values()),
            missing_channels_by_number={
                ch: sum(ch not in observed for observed in passes.values()) for ch in sorted(known)
            },
            unexpected_channel_passes=sum(bool(observed - known) for observed in passes.values()),
            observed_channels_by_number=dict(sorted(Counter(ch for obs in passes.values() for ch in obs).items())),
            gps_passes=len(vehicle_gps),
            passes_with_gps=len(passes.keys() & vehicle_gps),
            gps_only_passes=len(vehicle_gps - passes.keys()),
            duplicate_file_keys=sum(n - 1 for key, n in counts.items() if key[0] == vehicle),
            unrecognized_files={folder: ignored[(vehicle, folder)] for folder in FOLDERS},
        )
        by_section = []
        for region in sorted({int(key[4]) for key in passes}):
            section = {key: observed for key, observed in passes.items() if int(key[4]) == region}
            by_section.append(dict(
                region=region, passes=len(section), passes_with_gps=len(section.keys() & vehicle_gps),
                complete_channel_passes=sum(known <= observed for observed in section.values()),
            ))
        summaries.append(dict(**summary, regions=by_section))
    return summaries


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Folder containing LRV4306 and LRV4313")
    parser.add_argument("--canonical-zip", type=Path, help="Optional local publisher data_files.zip")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    local = scan(local_members(args.root))
    report = dict(dataset_record=RECORD, validation_scope="File names and pass identities only",
                  pass_identity="Vehicle, date, sequence pair, region, direction. File serial excluded.",
                  local=summarize(*local))
    if args.canonical_zip:
        canonical = scan(zip_members(args.canonical_zip))
        local_keys = set(local[0])
        canonical_keys = set(canonical[0])
        if not canonical_keys or any(
            not any(key[:2] == (vehicle, folder) for key in canonical_keys)
            for vehicle in VEHICLES for folder in FOLDERS
        ):
            raise ValueError("ZIP lacks a recognized accelerometer or GPS inventory for one or both vehicles")
        report["canonical"] = summarize(*canonical)
        report["archive_reconciliation"] = [
            dict(vehicle=vehicle, folder=folder,
                 canonical_files=sum(key[:2] == (vehicle, folder) for key in canonical_keys),
                 canonical_missing_locally=sum(key[:2] == (vehicle, folder) for key in canonical_keys - local_keys),
                 local_keys_absent_from_zip=sum(key[:2] == (vehicle, folder) for key in local_keys - canonical_keys))
            for vehicle in VEHICLES for folder in FOLDERS
        ]
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(f"Wrote inventory to {args.output}")


if __name__ == "__main__":
    main()
