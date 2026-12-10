"""Extract DR-Train features with byte-verified Phase II membership and private output."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import platform
import re
import shutil
from time import perf_counter, process_time
from zipfile import ZipFile

import numpy as np
from scipy import signal
from scipy.spatial import cKDTree
from scipy.stats import kurtosis, skew

from audit_dr_train_publisher_cohort import count
from dr_train_canonical_inventory import ARCHIVE_BYTES, ARCHIVE_MD5
from dr_train_validate_manifest import load_numeric
from recheck_dr_train_channel_eight import digest, identity, read_rows
from run_dr_train_canonical_numeric_qc import PINNED, read_json, summarize, write_json

SOURCE = "b64f0de7080cd267a5e036ad8dd28330a365a0e1"
PUBLISHER_NOMINAL_RATE = 1600
BATCH = 40
BANDS = (0.003125, 0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.5)
PASS = "numeric_qc_pass"
MOUNTS = {
    "LRV4306": ("truck_x", "truck_y", "truck_z", "front_cabinet", "rear_cabinet"),
    "LRV4313": ("front_cabinet", "rear_cabinet", "front_cabin_x", "front_cabin_y",
                "front_cabin_z", "rear_cabin_x", "rear_cabin_y", "rear_cabin_z"),
}
CABINETS = ("front_cabinet", "rear_cabinet")


def check_membership(path, manifest, checkpoints):
    expected = read_json(PINNED / "publisher_pass_eligibility.json")
    inventory = PINNED / "canonical_inventory_verified.json"
    numeric = read_json(PINNED / "numeric_qc_summary.json")
    stamp = read_json(checkpoints / "run.json")
    stat = path.stat()
    if (stat.st_size != ARCHIVE_BYTES or stamp["bytes"] != stat.st_size
            or stamp["mtime_ns"] != stat.st_mtime_ns
            or Path(stamp["archive"]).resolve() != path.resolve()
            or read_json(inventory)["publisher_md5"] != ARCHIVE_MD5
            or read_json(inventory)["mode"] != "full archive size and publisher MD5 verified"
            or digest(inventory) != expected["prior_verified_inventory_sha256"]
            or digest(manifest) != expected["local_manifest_sha256"]):
        raise ValueError("Archive identity or publisher membership fingerprint changed")
    for key in ("rule_sha256", "verified_inventory_sha256", "manifest_sha256", "batch_size", "dependencies"):
        if stamp[key] != numeric[key]:
            raise ValueError(f"Numeric QC stamp disagrees on {key}")

    rows = read_rows(manifest)
    members = {identity(row): row for row in rows if not row["blockers"]}
    all_batches = sorted(checkpoints.glob("batch_*.json"))
    size = stamp["batch_size"]
    if [p.name for p in all_batches] != [f"batch_{i:05d}.json" for i in range(0, len(members), size)]:
        raise ValueError("Numeric QC batch sequence incomplete")
    batches = [read_json(file) for file in all_batches]
    if any(len(batch) != min(size, len(members) - i * size) for i, batch in enumerate(batches)):
        raise ValueError("Numeric QC batch length changed")
    outcomes = [row for batch in batches for row in batch]
    qc = {tuple(row["identity"]): row["sensors"] for row in outcomes}
    if (len({identity(row) for row in rows}) != len(rows) or count(rows) != expected["overall"]
            or len(qc) != len(outcomes) or qc.keys() != members.keys()):
        raise ValueError("Numeric QC and publisher eligibility identities disagree")
    for key, value in summarize(outcomes).items():
        if value != numeric[key]:
            raise ValueError(f"Recomputed Phase II aggregate differs on {key}")
    cohort = {}
    for key, row in members.items():
        sensors = qc[key]
        if all(item["status"] == PASS for item in sensors.values()):
            cohort[key] = {**row, "quality_control": sensors}
    return cohort, {
        "source_phase2_commit": SOURCE, "publisher_archive_bytes": ARCHIVE_BYTES,
        "publisher_archive_md5": ARCHIVE_MD5,
        "publisher_manifest_sha256": digest(manifest),
        "numeric_qc_batches": len(all_batches),
        "numeric_qc_checkpoint_tree_sha256": hashlib.sha256(
            "".join(digest(file) for file in all_batches).encode()
        ).hexdigest(),
        "phase2_candidates": len(rows), "structural_exclusions": len(rows) - len(qc),
        "numeric_review": len(qc) - len(cohort), "level1_eligible": len(cohort),
        "region4_level1": sum(key[4] == 4 for key in cohort),
        "level3_eligible": 0,
    }


def checked_read(archive, name, record, variable):
    payload = archive.read(name)
    if hashlib.sha256(payload).hexdigest() != record["payload_sha256"]:
        raise ValueError("Archive member fingerprint differs from prior numeric QC")
    return load_numeric(BytesIO(payload), variable)


def spectrum(x, fs=1.0, window=4096):
    frequency, psd = signal.welch(x, fs=fs, nperseg=min(window, len(x)),
                                  detrend="constant", scaling="density")
    bin_width = frequency[1]
    energy = psd * bin_width
    energy[0] = 0
    total = energy.sum()
    if total == 0:
        return {"dominant_cycles_per_sample": None, "spectral_entropy": None,
                **{f"band_{i}": 0.0 for i in range(len(BANDS) - 1)}}
    probability = energy[energy > 0] / total
    return {"dominant_cycles_per_sample": float(frequency[energy.argmax()]),
            "spectral_entropy": float(-(probability * np.log(probability)).sum() / np.log(len(energy) - 1)),
            **{f"band_{i}": float(energy[(frequency >= low) & (
                (frequency <= high) if high == fs / 2 else (frequency < high))].sum())
               for i, (low, high) in enumerate(zip(BANDS, BANDS[1:]))}}


def features(x, fs=1.0, window=4096):
    low, median, high = np.percentile(x, [1, 50, 99])
    centered = x - median
    rms = float(np.sqrt(np.mean(centered ** 2)))
    peak = float(np.max(np.abs(centered)))
    nonconstant = np.std(x) > np.finfo(float).eps * max(1, abs(median))
    delay = 16
    residual = x - np.mean(x)
    autocorrelation = None
    if nonconstant and len(x) > delay:
        autocorrelation = float((residual[delay:] @ residual[:-delay]) / (residual @ residual))
    return {
        "samples": len(x), "raw_rms": float(np.sqrt(np.mean(x ** 2))), "centered_rms": rms,
        "mad": float(np.median(abs(centered))), "p01": float(low), "median": float(median),
        "p99": float(high), "peak": peak, "peak_to_peak": float(np.ptp(x)),
        "crest_factor": peak / rms if rms else None,
        "impulse_factor": peak / np.mean(abs(centered)) if rms else None,
        "excess_kurtosis": float(kurtosis(x, bias=False)) if nonconstant else None,
        "skewness": float(skew(x, bias=False)) if nonconstant else None,
        "acf_16_samples": autocorrelation,
        **spectrum(x, fs, window),
    }


def variants(x, key, mount):
    seed = int.from_bytes(hashlib.sha256(repr((key, mount)).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    reduced = signal.resample_poly(x, 1, 2)
    noise = rng.normal(0, 0.1 * np.std(x), size=len(x))
    return {"short_windows": spectrum(x, window=2048),
            "resampled": spectrum(reduced, fs=0.5, window=2048),
            "noise": features(x + noise)}


def waveform_fingerprints(x):
    # Include the full decoded vector so different file containers or dtypes can match.
    exact = hashlib.sha256(x.astype("<f8", copy=False).tobytes()).hexdigest()
    prefix = x[:4096]
    deviation = float(prefix.std())
    # A coarse shortlist only, with no implication that missed duplicates are absent.
    if len(prefix) < 4096 or deviation == 0:
        return exact, None
    standardized = (prefix - prefix.mean()) / deviation
    return exact, np.round(standardized[::16], 4).tolist()


def xy(lon, lat):
    return np.column_stack(((np.asarray(lon) + 80) * 84_900,
                            (np.asarray(lat) - 40.4) * 111_195))


def load_layouts(archive):
    layouts = defaultdict(dict)
    for name in archive.namelist():
        match = re.fullmatch(r"ground_truth_rail_layout_GPS/region(\d+)_(inbound|outbound)\.csv", name)
        if match:
            raw = np.loadtxt(BytesIO(archive.read(name)), delimiter=",", usecols=(0, 1, 2))
            layouts[int(match[1])][match[2]] = (raw[:, 0], cKDTree(xy(raw[:, 2], raw[:, 1])))
    if len(layouts) != 7 or 4 in layouts or any(len(routes) != 2 for routes in layouts.values()):
        raise ValueError("Unexpected directional geometry coverage")
    return layouts


def gps_support(gps, layouts):
    time_seconds = (gps[:, 4] - gps[0, 4]) * 86400
    dt = np.diff(time_seconds)
    coords = xy(gps[:, 0], gps[:, 1])
    result = {"gps_fixes": len(gps), "gps_seconds": float(time_seconds[-1]),
              "gps_reported_velocity_median_native": float(np.median(gps[:, 3])),
              "duplicate_timestamps": int(np.sum(dt == 0)), "gaps_over_3s": int(np.sum(dt > 3)),
              "status": "no_directional_layout" if not layouts else "poor_route_support"}
    matches = []
    for direction, (chain, tree) in layouts.items():
        distance, index = tree.query(coords)
        near = distance <= 15
        if len(gps) < 20 or near.mean() < 0.9 or np.any(dt <= 0) or np.any(dt > 3):
            continue
        on_route = chain[index[near]]
        steps = np.diff(on_route)
        start, end = np.median(on_route[:5]), np.median(on_route[-5:])
        if abs(end - start) < 200 or np.abs(steps).sum() > 1.5 * abs(on_route[-1] - on_route[0]):
            continue
        # Publisher defines movement south to north as inbound.
        northing_progress = np.median(coords[near][-5:, 1]) - np.median(coords[near][:5, 1])
        if abs(northing_progress) < 50 or (northing_progress > 0) != (direction == "inbound"):
            continue
        contiguous = near[1:] & near[:-1]
        signed_speed = np.diff(chain[index])[contiguous] / dt[contiguous] * np.sign(end - start)
        # Chainage over time is a pass-level operating-speed surrogate. It cannot
        # locate an accelerometer window in the absence of clock registration.
        interval_s = np.diff(time_seconds[near])
        mean_speed = abs(float(end - start)) / float(time_seconds[near][-3] - time_seconds[near][2])
        if not 1 <= mean_speed <= 24 or np.mean(abs(signed_speed) > 30) > 0.05:
            continue
        matches.append(dict(layout_direction=direction, chainage_start_m=float(start),
                            chainage_end_m=float(end), route_coverage=float(near.mean()),
                            speed_proxy_m_s=mean_speed, usable_intervals=int(np.sum(interval_s <= 3))))
    if len(matches) == 1:
        result.update(matches[0], status="route_supported")
    return result


def representative(cohort):
    groups = defaultdict(list)
    for key in cohort:
        groups[key[0], key[4], key[5]].append(key)
    return {sorted(group)[len(group) // 2] for group in groups.values()}


def extract_batch(archive, rows, cohort, layouts, members):
    metrics = dict(member_uncompressed_bytes=0, member_compressed_bytes=0, read_decode_seconds=0.0,
                   feature_seconds=0.0)
    output = {key: dict(identity=list(key), channels={}) for key in rows}
    jobs = []
    for key in rows:
        row = cohort[key]
        jobs.extend((members[name].header_offset, key, channel, name)
                    for channel, name in {**row["accelerometer_files"], "gps": row["gps_file"]}.items())
    for _, key, channel, name in sorted(jobs):
        started = perf_counter()
        array = checked_read(archive, name, cohort[key]["quality_control"][channel],
                             "save_var_gps" if channel == "gps" else "save_var")
        metrics["read_decode_seconds"] += perf_counter() - started
        metrics["member_uncompressed_bytes"] += members[name].file_size
        metrics["member_compressed_bytes"] += members[name].compress_size
        started = perf_counter()
        if channel == "gps":
            output[key]["gps"] = gps_support(array, layouts.get(key[4], {}))
        else:
            mount = MOUNTS[key[0]][int(channel) - 1]
            waveform = array.ravel().astype(float, copy=False)
            entry = features(waveform)
            if mount in CABINETS:
                entry["variants"] = variants(waveform, key, mount)
            entry["decoded_hash"], entry["duplicate_signature"] = waveform_fingerprints(waveform)
            output[key]["channels"][mount] = entry
        metrics["feature_seconds"] += perf_counter() - started
    return dict(rows=list(output.values()), metrics=metrics)


def public_summary(batches, provenance, cohort, mode):
    rows = [row for batch in batches for row in batch["rows"]]
    groups = Counter((row["identity"][0], row["identity"][1]) for row in rows)
    acquisitions = Counter(tuple(row["identity"][:4]) for row in rows)
    route = Counter(row["gps"]["status"] for row in rows)
    all_hashes = defaultdict(set)
    feature_values = defaultdict(lambda: defaultdict(list))
    by_channel = defaultdict(list)
    for row in rows:
        key = tuple(row["identity"])
        for mount, entry in row["channels"].items():
            all_hashes[entry["decoded_hash"]].add(key)
            if entry["duplicate_signature"] is not None:
                by_channel[key[0], mount, entry["samples"]].append((key, entry["duplicate_signature"]))
            feature_values[key[0], mount]["samples_over_gps_seconds"].append(
                entry["samples"] / row["gps"]["gps_seconds"])
            for name, value in entry.items():
                if isinstance(value, (int, float)):
                    feature_values[key[0], mount][name].append(value)
    exact = [keys for keys in all_hashes.values() if len(keys) > 1]
    possible_pairs = set()
    for group in by_channel.values():
        if len(group) < 2:
            continue
        tree = cKDTree([signature for _, signature in group])
        for left, right in tree.query_pairs(0.16):
            if group[left][0] != group[right][0]:
                possible_pairs.add(tuple(sorted((group[left][0], group[right][0]))))
    quantiles = [
        {"vehicle": vehicle, "mount": mount, "features": {
            name: {"n": len(values), "p05_p50_p95": np.quantile(values, [0.05, 0.5, 0.95]).tolist()}
            for name, values in sorted(cols.items())}}
        for (vehicle, mount), cols in sorted(feature_values.items())
    ]
    timings = Counter()
    for batch in batches:
        timings.update(batch["metrics"])
    return {
        "mode": mode, **provenance, "feature_traversals": len(rows),
        "feature_waveforms": sum(len(row["channels"]) for row in rows),
        "accepted_by_vehicle": dict(Counter(key[0] for key in cohort)),
        "feature_by_vehicle_region": [dict(vehicle=v, region=r, n=n) for (v, r), n in sorted(
            Counter((row["identity"][0], row["identity"][4]) for row in rows).items())],
        "geometry_screen": dict(route), "level2_route_gps_supported": route["route_supported"],
        "level2_waveform_position_supported": 0,
        "level2_synchronized_interchannel_supported": 0,
        "vehicle_days": len(groups), "recording_dates": len({day for _, day in groups}),
        "publisher_sequence_acquisitions": len(acquisitions),
        "multi_traversal_acquisitions": sum(n > 1 for n in acquisitions.values()),
        "decoded_exact_duplicate_groups": len(exact),
        "traversals_with_decoded_duplicates": len(set().union(*exact)),
        "potential_near_duplicate_pairs": len(possible_pairs),
        "potential_near_duplicate_traversals": len({key for pair in possible_pairs for key in pair}),
        "processing": dict(timings), "feature_quantiles_by_mount": quantiles,
    }


def run(args):
    start = perf_counter()
    cpu = process_time()
    cohort, provenance = check_membership(args.archive, args.manifest, args.qc_private)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Derived private records require an output directory outside the worktree")
    free = shutil.disk_usage(args.output).free
    if free < 2 * 1024 ** 3:
        raise ValueError("Require 2 GiB scratch space for checkpointing and the private manifest")
    picked = representative(cohort) if args.mode == "pilot" else set(cohort)
    current = {"frequency_unit": "cycles_per_original_sample", "bands": list(BANDS), "batch_size": BATCH, "mode": args.mode, "selected": len(picked),
               "runner_sha256": digest(Path(__file__)),
               "qc_checkpoint_tree_sha256": provenance["numeric_qc_checkpoint_tree_sha256"],
               "publisher_manifest_sha256": provenance["publisher_manifest_sha256"],
               "dependencies": {"python": platform.python_version(), **{
                   name: version(name) for name in ("numpy", "scipy", "h5py")}}}
    stamp_path = args.output / "run.json"
    if stamp_path.exists() and read_json(stamp_path) != current:
        raise ValueError("Private output has a different processing fingerprint")
    write_json(stamp_path, current)
    manifest_path = args.output / "private_cohort.json"
    if not manifest_path.exists():
        write_json(manifest_path, [
            {**row, "publisher_nominal_rate_hz": PUBLISHER_NOMINAL_RATE, "mounts": MOUNTS[key[0]],
             "amplitude_units": "publisher signal units, calibration unverified",
             "geometry_available": key[4] != 4, "maintenance_eligible": False}
            for key, row in sorted(cohort.items())])
    before = args.archive.stat()
    batches = []
    with ZipFile(args.archive) as archive:
        members = {member.filename: member for member in archive.infolist()}
        layouts = load_layouts(archive)
        ordered = sorted(picked, key=lambda key: min(
            members[name].header_offset for name in cohort[key]["accelerometer_files"].values()))
        for position in range(0, len(ordered), BATCH):
            keys = ordered[position:position + BATCH]
            file = args.output / f"features_{position:05d}.json"
            if file.exists():
                batch = read_json(file)
            else:
                t0, c0 = perf_counter(), process_time()
                batch = extract_batch(archive, keys, cohort, layouts, members)
                batch["metrics"].update(wall_seconds=perf_counter() - t0, cpu_seconds=process_time() - c0)
                write_json(file, batch)
            if [tuple(row["identity"]) for row in batch["rows"]] != keys:
                raise ValueError("Feature checkpoint identities changed")
            batches.append(batch)
            print(f"{args.mode} features {position + len(keys)}/{len(ordered)}", flush=True)
    after = args.archive.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Archive changed during feature extraction")
    summary = public_summary(batches, provenance, cohort, args.mode)
    summary.update(run_fingerprint=current, free_bytes_at_start=free,
                   private_output_bytes=sum(file.stat().st_size for file in args.output.glob("*.json")),
                   process_wall_seconds=perf_counter() - start, process_cpu_seconds=process_time() - cpu)
    write_json(args.output / "aggregate.json", summary)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("archive", "manifest", "qc-private", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("pilot", "full"))
    run(parser.parse_args())
