"""Validate numeric waveforms and GPS in a provenance-selected DR-Train manifest."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError


def load_numeric(path, name):
    try:
        array = loadmat(path, variable_names=[name])[name]
    except NotImplementedError:
        with h5py.File(path, "r") as mat:
            array = np.asarray(mat[name])
            if name == "save_var_gps":
                array = array.T
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError("nonfinite or nonnumeric payload")
    return array


def sensor_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise OSError("invalid local path in reconstruction manifest")
    return path


def validate(task):
    root, row = task
    errors = set()
    samples = {}
    for channel, relative in row["accelerometer_files"].items():
        try:
            signal = load_numeric(sensor_path(root, relative), "save_var")
            if signal.ndim not in (1, 2) or (signal.ndim == 2 and min(signal.shape) != 1) or signal.size < 256:
                raise ValueError("invalid waveform dimensions or length")
            samples[channel] = int(signal.size)
        except (OSError, MatReadError, KeyError, ValueError, TypeError, IndexError, OverflowError):
            errors.add("waveform_decode_or_integrity_error")
    duration = None
    try:
        gps = load_numeric(sensor_path(root, row["gps_file"]), "save_var_gps")
        if gps.ndim != 2 or gps.shape[0] < 2 or gps.shape[1] < 5:
            raise ValueError("missing GPS columns or observations")
        longitude, latitude, timestamp = gps[:, 0], gps[:, 1], gps[:, 4]
        if np.any(abs(latitude) > 90) or np.any(abs(longitude) > 180) or np.any(np.diff(timestamp) < 0):
            raise ValueError("invalid GPS coordinates or time order")
        duration = float((timestamp[-1] - timestamp[0]) * 86400)
        if duration <= 0:
            raise ValueError("GPS duration unavailable")
    except (OSError, MatReadError, KeyError, ValueError, TypeError, IndexError, OverflowError):
        errors.add("gps_decode_or_integrity_error")
    return dict(
        canonical_vehicle=row["canonical_vehicle"], date=row["date"], seq_a=row["seq_a"], seq_b=row["seq_b"],
        region=row["region"], direction=row["direction"], maintenance_crosswalk_review=row["maintenance_crosswalk_review"],
        validation_status="review" if errors else "numeric_qc_pass", blockers=sorted(errors),
        signal_samples=samples, gps_duration_seconds=duration,
    )


def run(root, input_dir, output, workers, limit):
    manifest = input_dir / "traversal_manifest.jsonl"
    with manifest.open("rb") as data:
        payload = data.read()
    digest = hashlib.sha256(payload).hexdigest()
    report = json.loads((input_dir / "summary.json").read_text(encoding="utf-8"))
    if digest != report["local_artifact_sha256"][manifest.name]:
        raise ValueError("Candidate traversal manifest does not match its recorded digest")
    rows = [json.loads(line) for line in payload.splitlines()]
    candidates = [row for row in rows if row["provenance_status"] == "candidate"]
    if not candidates:
        raise ValueError("No provenance candidates available")
    if limit:
        # Spread the smoke cohort over the manifest, including both vehicle sections.
        sample = [candidates[i] for i in np.linspace(0, len(candidates) - 1, min(limit, len(candidates)), dtype=int)]
    else:
        sample = candidates
    output.mkdir(parents=True, exist_ok=False)
    counts, failures = Counter(), Counter()
    with (output / "waveform_qc.jsonl").open("x", encoding="utf-8") as out, ProcessPoolExecutor(workers) as pool:
        tasks = ((root, row) for row in sample)
        for idx, result in enumerate(pool.map(validate, tasks), 1):
            counts[result["canonical_vehicle"], result["validation_status"]] += 1
            failures.update(result["blockers"])
            out.write(json.dumps(result, allow_nan=False) + "\n")
            if idx % 100 == 0:
                print(f"Decoded {idx}/{len(sample)} candidate traversals", flush=True)
    with (output / "summary.json").open("x", encoding="utf-8") as out:
        json.dump(dict(provenance_manifest_sha256=digest, candidate_count=len(candidates),
                       tried_count=len(sample), full_candidate_coverage=len(candidates) == len(sample),
                       outcomes=[dict(vehicle=v, status=s, count=n) for (v, s), n in sorted(counts.items())],
                       blockers=dict(failures), crosswalk_validated=False), out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Optional uniform smoke sample. Default validates all candidates.")
    args = parser.parse_args()
    if args.workers < 1 or args.limit < 0:
        parser.error("workers must be positive and limit must be nonnegative")
    run(args.root.resolve(), args.input, args.output, args.workers, args.limit)
