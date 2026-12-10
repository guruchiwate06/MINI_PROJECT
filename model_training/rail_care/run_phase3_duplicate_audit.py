"""Characterize decoded equality using authenticated private Phase III features."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from recheck_dr_train_channel_eight import digest, identity
from run_dr_train_canonical_numeric_qc import read_json, write_json
from run_phase3_waveforms import MOUNTS


def summarize(rows, source):
    waveforms = defaultdict(list)
    all_channels = defaultdict(list)
    for row in rows:
        key = tuple(row["identity"])
        mounts = MOUNTS[key[0]]
        hashes = tuple(row["channels"][mount]["decoded_hash"] for mount in mounts)
        all_channels[key[0], hashes].append(key)
        for channel, decoded_hash in enumerate(hashes, start=1):
            sha = source[key]["quality_control"][str(channel)]["payload_sha256"]
            waveforms[decoded_hash].append((key, sha))

    exact = [entries for entries in waveforms.values() if len({key for key, _ in entries}) > 1]
    bundle_groups = [keys for keys in all_channels.values() if len(keys) > 1]
    paired = Counter()
    for group in bundle_groups:
        for a, b in combinations(group, 2):
            paired["whole_channel_pairs"] += 1
            paired["same_publisher_date"] += a[1] == b[1]
            paired["same_publisher_sequence_pair"] += a[2:4] == b[2:4]
            paired["same_vehicle_date_sequence"] += a[:4] == b[:4]
            paired["same_region_and_direction"] += a[4:6] == b[4:6]
            paired["same_gps_file_bytes"] += (
                source[a]["quality_control"]["gps"]["payload_sha256"] ==
                source[b]["quality_control"]["gps"]["payload_sha256"]
            )
    keys = {key for entries in exact for key, _ in entries}
    return {
        "decoded_duplicate_groups": len(exact),
        "duplicate_traversals": len(keys),
        "duplicate_traversals_by_vehicle": dict(Counter(key[0] for key in keys)),
        "decoded_duplicate_groups_spanning_dates": sum(
            len({key[1] for key, _ in group}) > 1 for group in exact),
        "decoded_duplicate_groups_all_file_hashes_differ": sum(
            len({sha for _, sha in group}) == len(group) for group in exact),
        "exact_all_channel_duplicate_groups": len(bundle_groups),
        "exact_all_channel_group_size_histogram": dict(Counter(str(len(group)) for group in bundle_groups)),
        "exact_all_channel_pair_agreement": dict(paired),
    }


def run(root, output):
    if root.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Private feature storage belongs outside the worktree")
    summary_path = root / "aggregate.json"
    aggregate = read_json(summary_path)
    source = {identity(row): row for row in read_json(root / "private_cohort.json")}
    rows = [row for file in sorted(root.glob("features_*.json")) for row in read_json(file)["rows"]]
    if aggregate["mode"] != "full" or len(rows) != aggregate["level1_eligible"] or {
        tuple(row["identity"]) for row in rows
    } != source.keys() or len(source) != len(rows):
        raise ValueError("Feature checkpoints and the private cohort disagree")
    results = summarize(rows, source)
    if (results["decoded_duplicate_groups"] != aggregate["decoded_exact_duplicate_groups"]
            or results["duplicate_traversals"] != aggregate["traversals_with_decoded_duplicates"]):
        raise ValueError("Duplicate counts fail the independent feature reconciliation")
    write_json(output, {
        "feature_aggregate_sha256": digest(summary_path),
        "analysis_script_sha256": digest(Path(__file__)),
        "source_phase2_commit": aggregate["source_phase2_commit"],
        "scope": "Aggregate comparisons of publisher sequence and region metadata, decoded exact waveform equality, and GPS file-byte equality.",
        **results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.features, args.output)
