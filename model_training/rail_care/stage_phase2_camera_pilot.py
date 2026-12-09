"""Stage a blinded, local Rail-VIVID frame pilot for two independent reviewers."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
import csv
import hashlib
import json

PREPARED = Path(__file__).resolve().parents[2] / "model_training/artifacts/railvivid_v1"
FOLD1 = "c66b7fbb67e3fe83bdcf"
STRATA = {"near": (0.0, 8.0), "away": (30.0, float("inf"))}
SEED = 73139
LABEL_FIELDS = ("visible_marker", "marker_polygon", "track_polygon", "rail_heads", "sleepers", "ballast",
                "joints", "turnouts", "background", "occlusion", "quality", "uncertain_reason")


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, fieldnames, records):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def stage(raw, output, publish_summary):
    if output.exists() or publish_summary.exists():
        raise FileExistsError("Choose fresh packet and summary destinations")
    manifest = rows(PREPARED / "splits" / FOLD1 / "manifest.csv")
    train_runs = {row["run_id"] for row in manifest if row["partition"] == "train"}
    reserved_runs = {row["run_id"] for row in manifest if row["partition"] != "train"}
    if train_runs & reserved_runs or not train_runs:
        raise ValueError("Training and reserved traversal IDs must be disjoint")
    sites = [float(row["chainage_m"]) for row in rows(PREPARED / "sites.csv")]
    options = defaultdict(list)
    for frame in rows(PREPARED / "frames.csv"):
        run = frame["run_id"]
        if run not in train_runs or frame["rejection_reason"]:
            continue
        distance = min(abs(float(frame["chainage_m"]) - site) for site in sites)
        for stratum, (low, high) in STRATA.items():
            if low <= distance <= high:
                options[run, stratum].append(frame)

    random = Random(SEED)
    root = raw.resolve(strict=True)
    selected, hashes = [], set()
    for run in sorted(train_runs):
        for stratum in STRATA:
            candidates = sorted(options[run, stratum], key=lambda r: r["frame_id"])
            random.shuffle(candidates)
            for frame in candidates:
                path = (root / frame["relative_path"]).resolve(strict=True)
                if not path.is_relative_to(root) or path.suffix.lower() not in (".jpg", ".jpeg"):
                    raise ValueError("Frame locator is outside the permitted JPEG corpus")
                data = path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                if len(data) != int(frame["bytes"]) or data[:2] != b"\xff\xd8":
                    raise ValueError(f"Frame does not match release identity: {frame['frame_id']}")
                if digest not in hashes:
                    hashes.add(digest)
                    selected.append((run, stratum, frame, data, digest))
                    break
            else:
                raise ValueError(f"No eligible unique frame in {run}, {stratum}")

    random.shuffle(selected)
    images = output / "reviewer_packet" / "images"
    images.mkdir(parents=True)
    mapping, blank = [], []
    for index, (run, stratum, frame, data, digest) in enumerate(selected, 1):
        image_id = f"pilot-{index:03d}"
        (images / f"{image_id}.jpg").write_bytes(data)
        blank.append({"image_id": image_id})
        mapping.append(dict(image_id=image_id, run_id=run, sample_stratum=stratum,
                            frame_id=frame["frame_id"], sha256=digest))
    write_rows(output / "coordinator_mapping.csv", list(mapping[0]), mapping)
    for reviewer in ("A", "B"):
        write_rows(images.parent / f"reviewer_{reviewer}.csv", ("image_id", *LABEL_FIELDS), blank)
    counts = Counter((row["run_id"].split("_")[0], row["sample_stratum"]) for row in mapping)
    summary = dict(
        seed=SEED, protocol="One random eligible JPEG per development run per declared nearest-reference stratum.",
        train_runs=len(train_runs), held_out_runs=len(reserved_runs), unique_frames=len(selected),
        counts=[dict(direction=direction, stratum=stratum, frames=n) for (direction, stratum), n in sorted(counts.items())],
        mask_labels="Pending two independent human reviewers",
        source_manifest_sha256=hashlib.sha256((PREPARED / "frames.csv").read_bytes()).hexdigest(),
        staging_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    publish_summary.parent.mkdir(parents=True, exist_ok=True)
    publish_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Staged {len(selected)} unique JPEGs from {len(train_runs)} training-only traversals in {output}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Local packet, kept outside the Git checkout")
    parser.add_argument("--summary", type=Path, required=True, help="Aggregate-only publishable QC record")
    args = parser.parse_args()
    stage(args.raw, args.output, args.summary)
