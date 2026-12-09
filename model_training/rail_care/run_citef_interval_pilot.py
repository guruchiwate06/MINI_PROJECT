"""Bounded vibration transfer check on the independent CITEF corrugation release."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat


RECORD = "https://zenodo.org/records/16569018"
REFERENCE = "https://www.mdpi.com/2227-7390/13/17/2815#sec2dot2"
FILES = {
    "Run_40kmh_E2toE1.mat": (192214254, "27c5cd89475dd9d6ff66a628a417439b"),
    "Run_50kmh_E1toE2.mat": (156289955, "86cdd904803e4f75edbf34b2f5bd4d04"),
    "Run_60kmh_E2toE1.mat": (140679993, "7c4c5333e19431e7f04faa5989994f7d"),
    "Run_75kmh_E1toE2.mat": (117871208, "44fec52ba397cc5197a31ab22d48c481"),
}
INTERVALS = {"A": (4855, 4914), "B": (5239, 5326)}
KEYS = ("Vi_pks", "Vi_y", "Vi_t", "Vi_Speed")
GUARD_M = 10
MIN_SAMPLES_PER_M = 20
MIN_SPAN_M = 0.90
MAX_GAP_M = 0.10


def file_digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def arrays(path):
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as source:
            return {key: source[key][:] for key in KEYS}
    return loadmat(path, variable_names=KEYS)


def rms_by_metre(raw):
    distance = np.asarray(raw["Vi_pks"], dtype=float).ravel() * 1000
    time = np.asarray(raw["Vi_t"], dtype=float).ravel()
    speed = np.asarray(raw["Vi_Speed"], dtype=float).ravel()
    acceleration = np.asarray(raw["Vi_y"], dtype=float).squeeze()
    if acceleration.shape == (2, distance.size):
        acceleration = acceleration.T
    if (distance.size < 2 or acceleration.shape != (distance.size, 2)
            or time.shape != distance.shape or not speed.size
            or not all(np.isfinite(a).all() for a in (distance, acceleration, time, speed))):
        raise ValueError("Expected finite paired front-bogie channels, time and metre-aligned distance")
    if np.any(np.diff(distance) < -1e-6):
        raise ValueError("Distance is not ordered by increasing chainage as documented")
    dt = np.abs(np.diff(time))
    median_dt = np.median(dt)
    if not np.isclose(median_dt, 1 / 4000, rtol=0.10):
        raise ValueError("Vibration time step does not match 4 kHz metadata")
    index = np.floor(distance + 1e-8).astype(int)
    unique, starts, counts = np.unique(index, return_index=True, return_counts=True)
    result = {}
    for i, first, count in zip(unique, starts, counts, strict=True):
        d = distance[first:first + count]
        if count >= MIN_SAMPLES_PER_M and d[-1] - d[0] >= MIN_SPAN_M and np.max(np.diff(d)) <= MAX_GAP_M:
            values = acceleration[first:first + count]
            result[int(i)] = float(values.std(axis=0).mean())
    return result, {
        "samples_per_channel": int(distance.size),
        "median_sample_rate_hz": round(float(1 / median_dt), 2),
        "first_chainage_m": round(float(distance[0]), 3),
        "last_chainage_m": round(float(distance[-1]), 3),
        "eligible_metres": len(result),
        "speed_samples": int(speed.size),
    }


def contrast(rms, start, end):
    length = end - start
    spans = (range(start, end), range(start - GUARD_M - length, start - GUARD_M),
             range(end + GUARD_M, end + GUARD_M + length))
    retained = [[rms[m] for m in section if m in rms] for section in spans]
    count = [len(section) for section in retained]
    row = dict(interval_start_m=start, interval_end_m=end, expected_metres=length,
               target_metres=count[0], flank_left_metres=count[1], flank_right_metres=count[2])
    if count != [length] * 3:
        return dict(**row, status="incomplete_support", target_rms=None, flank_left_rms=None,
                    flank_right_rms=None, target_to_flank_ratio=None)
    target, left, right = [float(np.median(x)) for x in retained]
    if min(left, right) <= 0:
        raise ValueError("Flank RMS is zero, so contrast is undefined")
    return dict(**row, status="verified", target_rms=target, flank_left_rms=left,
                flank_right_rms=right, target_to_flank_ratio=target / np.sqrt(left * right))


def run(data, output):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    rows, qc = [], {}
    for name, (size, md5) in FILES.items():
        path = data / name
        if path.stat().st_size != size or file_digest(path, "md5") != md5:
            raise ValueError(f"Publisher size/checksum mismatch: {name}")
        rms, checked = rms_by_metre(arrays(path))
        qc[name] = dict(bytes=size, publisher_md5=md5, **checked)
        for interval, bounds in INTERVALS.items():
            rows.append(dict(run=name.removesuffix(".mat"), interval=interval, **contrast(rms, *bounds)))
    output.mkdir(parents=True)
    csv_path = output / "contrasts.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    protocol = {
        "record": RECORD, "reference": REFERENCE,
        "source_readme_md5": "49cce2731fa3405336d16806e555412f",
        "publisher_license": "CC BY 4.0", "source_protocol_sha256": file_digest(Path(__file__)),
        "endpoint": "Target median dynamic RMS / geometric mean of paired flank medians",
        "fixed_intervals_m": INTERVALS, "flank_guard_m": GUARD_M, "bin_width_m": 1,
        "minimum_bin_samples": MIN_SAMPLES_PER_M, "minimum_bin_sample_span_m": MIN_SPAN_M,
        "maximum_bin_inter_sample_gap_m": MAX_GAP_M,
        "input_qc": qc, "outputs": {"contrasts.csv": file_digest(csv_path)},
        "interpretation": "Descriptive positive-interval response contrast. Comparison flanks are unlabeled. Two selected locations on one independent route, each measured four times.",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder with four checksum-pinned MAT inputs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
