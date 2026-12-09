"""Verify the published benchmark aggregates without data access or model execution."""

from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path


EVIDENCE = Path(__file__).resolve().with_name("evidence")
BENCHMARKS = {
    "physics_baselines": ("summary.csv", "by_site.csv", "window_ap.csv"),
    "referral_optimization": ("summary.csv", "by_site.csv", "spatial_baselines.csv"),
    "frozen_workload_available": ("summary.csv",),
    "nuisance_controls": ("summary.csv", "by_fold.csv"),
    "dr_train_station_anchors": ("dated_station_anchors.csv",),
}
EXPECTED_ROWS = {"physics_baselines": 360, "referral_optimization": 1197, "frozen_workload_available": 585, "nuisance_controls": 21, "dr_train_station_anchors": 12}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path, expected):
    content = path.read_bytes()
    lf = content.replace(b"\r\n", b"\n")
    digests = {sha256(form).hexdigest() for form in (content, lf, lf.replace(b"\n", b"\r\n"))}
    if expected not in digests:
        raise ValueError(f"SHA-256 mismatch for {path}")


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(DictReader(stream))


def verify_pairing():
    folder = EVIDENCE / "referral_optimization"
    protocol = read_json(folder / "protocol.json")
    pairing = read_json(folder / "paired_policy_summary.json")
    if pairing["source_per_list_sha256"] != protocol["outputs"]["per_list.csv"]:
        raise ValueError("The paired summary refers to a different selection replay")
    pairs = pairing["matched_paired_rows"]
    if pairs != 8883 or pairing["source_total_rows"] != pairs * 3:
        raise ValueError("Unexpected number of matched policy lists")
    for row in pairing["pairwise_hit_comparison_all_rows"].values():
        if row["wins"] + row["ties"] + row["losses"] != pairs:
            raise ValueError("Wins, ties and losses do not sum to the paired cohort")


def verify_clean_shuffles():
    folder = EVIDENCE / "clean_block_permutations"
    protocol = read_json(folder / "protocol.json")
    result_path = folder / "clean_draws.csv"
    verify(result_path, protocol["outputs"][result_path.name])
    rows = read_table(result_path)
    seeds = [int(row["permutation_seed"]) for row in rows]
    if len(rows) != 1000 or seeds != list(range(1201, 2201)):
        raise ValueError("Unexpected deterministic clean-shuffle seed grid")

    scores = [int(row["matches"]) for row in rows]
    adaptive = protocol["adaptive_matches"]
    counts = (sum(x < adaptive for x in scores), scores.count(adaptive), sum(x > adaptive for x in scores))
    if counts != tuple(protocol[k] for k in ("below_adaptive", "tied_adaptive", "above_adaptive")):
        raise ValueError("Clean-shuffle outcome counts do not match the released summary")
    if (min(scores), max(scores), sum(scores) / len(scores)) != tuple(
        protocol[k] for k in ("minimum", "maximum", "mean_matches")
    ):
        raise ValueError("Clean-shuffle summary range or mean does not match the released outcomes")

    archived_path = EVIDENCE / "v01_controls" / "permutation_outcomes.csv"
    verify(archived_path, protocol["historical_sha256"])
    historical = [row for row in read_table(archived_path) if row["scenario"] == "clean"]
    shared_fields = ("permutation_seed", "matches", "moved_windows")
    if len(historical) != 20 or protocol["history_checked"] != 20 or any(
        any(a[k] != b[k] for k in shared_fields) for a, b in zip(rows[:20], historical, strict=True)
    ):
        raise ValueError("The first twenty clean shuffles disagree with the historical replay")
    print("Verified 1000 deterministic clean shuffles and reproduced the historical prefix")


def main():
    for study, files in BENCHMARKS.items():
        folder = EVIDENCE / study
        protocol = read_json(folder / "protocol.json")
        for name in files:
            verify(folder / name, protocol["outputs"][name])
        rows = read_table(folder / files[0])
        if len(rows) != EXPECTED_ROWS[study]:
            raise ValueError(f"Unexpected summary size for {study}")
        print(f"{study}: verified {len(files)} public files and {len(rows)} summary rows")
    verify_pairing()
    verify_clean_shuffles()
    print("Verified lineage and cohort size for the paired policy summary")


if __name__ == "__main__":
    main()
