"""Independently re-read and compare Phase III decoded-duplicate candidates."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
from pathlib import Path
import platform
from time import perf_counter, process_time
from zipfile import ZipFile

import h5py
import numpy as np
import scipy
from scipy.io import loadmat

from recheck_dr_train_channel_eight import digest
from run_dr_train_canonical_numeric_qc import read_json, write_json
from run_phase3_waveforms import MOUNTS, check_membership

SOURCE = "4be03cf83b626b8adde3e40354f49c0e1fd1948c"
FULL_DIGEST = "8e0cb24d19fd3bf93d21c086f59318515f0cde215188dd8d93fc6ca4d93adc6a"


def decoded(data, variable):
    try:
        array = loadmat(BytesIO(data), variable_names=[variable])[variable]
    except NotImplementedError:
        with h5py.File(BytesIO(data), "r") as source:
            array = source[variable][...].T
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError("Unexpected nonfinite or nonnumeric source array")
    return array


def compare_arrays(a, b):
    same_type = (a.dtype.kind, a.dtype.itemsize) == (b.dtype.kind, b.dtype.itemsize)
    # Cross-kind casting can collapse distinct large integers. Reject mismatched
    # native kinds/widths instead of silently choosing a common float type.
    normalized = (a.size == b.size and same_type and np.array_equal(a.ravel(), b.ravel()))
    return {"same_shape": a.shape == b.shape, "same_length": a.size == b.size,
            "same_native_type": same_type, "same_byte_order": a.dtype.byteorder == b.dtype.byteorder,
            "same_values_in_sample_order": bool(normalized),
            "same_decoded_array": bool(normalized and a.shape == b.shape)}


def checkpoint_rows(features, cohort):
    summary = features / "aggregate.json"
    if digest(summary) != FULL_DIGEST:
        raise ValueError("Phase III full feature aggregate fingerprint changed")
    files = sorted(features.glob("features_*.json"))
    if [p.name for p in files] != [f"features_{start:05d}.json" for start in range(0, len(cohort), 40)]:
        raise ValueError("Phase III checkpoint coverage changed")
    rows = [row for path in files for row in read_json(path)["rows"]]
    keys = [tuple(row["identity"]) for row in rows]
    if len(keys) != len(cohort) or set(keys) != set(cohort):
        raise ValueError("Cached feature cohort differs from authenticated archive membership")
    return rows


def candidate_pairs(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row["identity"])
        signature = tuple(row["channels"][mount]["decoded_hash"] for mount in MOUNTS[key[0]])
        groups[key[0], signature].append(key)
    pairs = [tuple(sorted(keys)) for keys in groups.values() if len(keys) > 1]
    if len(pairs) != 35 or any(len(pair) != 2 for pair in pairs):
        raise ValueError("Candidate bundle count differs from Phase III")
    return sorted(pairs)


def verified_member(archive, row, channel, variable):
    name = row["gps_file"] if channel == "gps" else row["accelerometer_files"][channel]
    member = archive.getinfo(name)
    payload = archive.read(member)
    actual = hashlib.sha256(payload).hexdigest()
    if actual != row["quality_control"][channel]["payload_sha256"]:
        raise ValueError("ZIP member differs from pinned QC")
    return decoded(payload, variable), actual, member.compress_size


def verify_pairs(path, cohort, pairs):
    evidence = Counter()
    durations = defaultdict(list)
    measures = Counter()
    verified = []
    with ZipFile(path) as archive:
        for a, b in pairs:
            if a == b or a[0] != b[0]:
                raise ValueError("Invalid candidate comparison")
            left, right = cohort[a], cohort[b]
            pair_equal = True
            lengths = [[], []]
            for channel in map(str, range(1, len(MOUNTS[a[0]]) + 1)):
                x, hx, bx = verified_member(archive, left, channel, "save_var")
                y, hy, by = verified_member(archive, right, channel, "save_var")
                comparison = compare_arrays(x, y)
                for name, flag in comparison.items():
                    evidence[name] += flag
                evidence["distinct_mat_sha256"] += hx != hy
                pair_equal &= comparison["same_decoded_array"]
                measures.update(channels_compared=1, compressed_bytes=bx + by)
                lengths[0].append(x.size)
                lengths[1].append(y.size)
            g1, h1, b1 = verified_member(archive, left, "gps", "save_var_gps")
            g2, h2, b2 = verified_member(archive, right, "gps", "save_var_gps")
            evidence["distinct_gps_sha256"] += h1 != h2
            evidence["distinct_decoded_gps"] += not compare_arrays(g1, g2)["same_decoded_array"]
            measures.update(compressed_bytes=b1 + b2)
            for key, length, fixes in zip((a, b), lengths, (g1, g2)):
                if fixes.ndim != 2 or fixes.shape[1] < 5:
                    raise ValueError("GPS is missing timestamp column")
                seconds = float((fixes[-1, 4] - fixes[0, 4]) * 86400)
                if seconds <= 0:
                    raise ValueError("GPS is missing positive time support")
                durations[key[0]].append(length[0] / seconds)
                evidence["traversals_with_equal_channel_lengths"] += len(set(length)) == 1
            measures.update(pairs_compared=1)
            if pair_equal:
                evidence["verified_all_channel_pairs"] += 1
                evidence["verified_pairs_different_dates"] += a[1] != b[1]
                evidence["verified_pairs_different_acquisition_group"] += a[:4] != b[:4]
                verified.append((a, b))
    return verified, dict(evidence), dict(measures), {
        v: {"n": len(xs), "p05_p50_p95_samples_per_gps_second": np.quantile(xs, [.05, .5, .95]).tolist()}
        for v, xs in durations.items()
    }


def run(args):
    start, cpu = perf_counter(), process_time()
    cohort, provenance = check_membership(args.archive, args.manifest, args.qc_private)
    rows = checkpoint_rows(args.features, cohort)
    pairs = candidate_pairs(rows)
    _, counts, measures, ratios = verify_pairs(args.archive, cohort, pairs)
    report = {"source_phase3_commit": SOURCE, "phase3_feature_aggregate_sha256": FULL_DIGEST,
              "publisher_archive_md5": provenance["publisher_archive_md5"],
              "publisher_manifest_sha256": provenance["publisher_manifest_sha256"],
              "script_sha256": digest(Path(__file__)),
              "dependencies": dict(python=platform.python_version(), numpy=np.__version__,
                                   scipy=scipy.__version__, h5py=h5py.__version__),
              "counts": counts, "work": measures, "timing_subset": ratios,
              "wall_seconds": perf_counter() - start, "cpu_seconds": process_time() - cpu,
              "scope": "Targeted independent readback of Phase III candidates. It does not rescreen the whole archive for new exact matches."}
    write_json(args.output, report)
    if counts.get("verified_all_channel_pairs") != len(pairs):
        raise ValueError("Some candidates were not independently confirmed")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("archive", "manifest", "qc-private", "features", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    run(parser.parse_args())
