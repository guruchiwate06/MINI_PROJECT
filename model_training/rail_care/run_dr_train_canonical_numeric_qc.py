"""Run resumable label-blind numeric QC on publisher-eligible DR-Train traversals."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile
import zlib

import h5py
import numpy as np
import scipy
from scipy.io.matlab import MatReadError

from dr_train_canonical_inventory import ARCHIVE_BYTES, ARCHIVE_MD5
from dr_train_inventory import VEHICLES
from recheck_dr_train_channel_eight import classify, digest, identity, read_rows
from dr_train_validate_manifest import load_numeric
from io import BytesIO
import hashlib
import os

BATCH_SIZE = 100
DATA_ERRORS = (KeyError, ValueError, TypeError, IndexError, OverflowError, OSError, MatReadError)
PINNED = Path(__file__).with_name("evidence") / "dr_train_phase2_archive"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                            prefix=path.name + ".", suffix=".tmp", delete=False) as out:
        json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
        name = out.name
    Path(name).replace(path)


def assess_gps(payload):
    try:
        array = load_numeric(BytesIO(payload), "save_var_gps")
    except DATA_ERRORS as error:
        return {"status": f"gps_mat_{type(error).__name__}"}
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 5:
        return {"status": "gps_shape"}
    lon, lat, timestamp = array[:, 0], array[:, 1], array[:, 4]
    if np.any(abs(lat) > 90) or np.any(abs(lon) > 180):
        return {"status": "gps_bounds"}
    # Subtract in floating point so integer timestamps cannot wrap.
    deltas = np.diff(timestamp.astype(float))
    duration = float(deltas.sum() * 86400)
    if not np.isfinite(duration) or np.any(deltas < 0) or duration <= 0:
        return {"status": "gps_time"}
    return {"status": "numeric_qc_pass", "fixes": len(timestamp), "duration_s": duration}


def derive(jobs, eligible, archive):
    results = {i: {"identity": list(identity(eligible[i])), "sensors": {}} for _, i, _, _ in jobs}
    for _, i, channel, member in sorted(jobs):
        try:
            payload = archive.read(member)
        except (BadZipFile, EOFError, zlib.error):
            outcome = {"status": "zip_member_integrity"}
        else:
            if channel == "gps":
                outcome = assess_gps(payload)
            else:
                status, shape = classify(payload)
                outcome = {"status": status, "shape": shape}
            if outcome["status"] == "numeric_qc_pass":
                outcome["payload_sha256"] = hashlib.sha256(payload).hexdigest()
        results[i]["sensors"][channel] = outcome
    return [results[i] for i in sorted(results)]


def summarize(results):
    by_vehicle = defaultdict(Counter)
    by_region = defaultdict(Counter)
    by_sensor = defaultdict(Counter)
    errors = Counter()
    hashes = defaultdict(set)
    for row in results:
        key = tuple(row["identity"])
        vehicle, _, _, _, region, _ = key
        sensors = row["sensors"]
        if set(sensors) != {"gps", *(str(i) for i in range(1, VEHICLES[vehicle] + 1))}:
            raise ValueError("Incomplete traversal QC")
        full_pass = all(record["status"] == "numeric_qc_pass" for record in sensors.values())
        status = "numeric_qc_pass" if full_pass else "review"
        by_vehicle[vehicle][status] += 1
        by_region[vehicle, region][status] += 1
        for channel, record in sensors.items():
            why = record["status"]
            by_sensor[vehicle, channel][why] += 1
            if why != "numeric_qc_pass":
                errors[why] += 1
            elif channel != "gps":
                hashes[record["payload_sha256"]].add(key)
    repeated = [keys for keys in hashes.values() if len(keys) > 1]
    return dict(
        vehicles=by_vehicle,
        regions=[dict(vehicle=v, region=r, **values) for (v, r), values in sorted(by_region.items())],
        sensors=[dict(vehicle=v, channel=ch, **values) for (v, ch), values in sorted(by_sensor.items())],
        field_failures=errors,
        exact_waveform_digests_shared_across_traversals=len(repeated),
        traversals_with_exact_waveform_shared=len(set().union(*repeated)),
        overall=dict(numeric_qc_pass=sum(v["numeric_qc_pass"] for v in by_vehicle.values()),
                     review=sum(v["review"] for v in by_vehicle.values())),
    )


def run(archive_path, manifest, output):
    membership = read_json(PINNED / "publisher_pass_eligibility.json")
    verified = read_json(PINNED / "canonical_inventory_verified.json")
    manifest_hash = digest(manifest)
    before = archive_path.stat()
    if (before.st_size != ARCHIVE_BYTES or verified["publisher_md5"] != ARCHIVE_MD5
            or verified["mode"] != "full archive size and publisher MD5 verified"
            or digest(PINNED / "canonical_inventory_verified.json") != membership["prior_verified_inventory_sha256"]
            or manifest_hash != membership["local_manifest_sha256"]):
        raise ValueError("Canonical archive and its private membership manifest must match verified evidence")

    output.mkdir(parents=True, exist_ok=True)
    private = output / "private"
    private.mkdir(exist_ok=True)
    stamp = dict(archive=str(archive_path.resolve()), bytes=ARCHIVE_BYTES, mtime_ns=before.st_mtime_ns,
                 verified_inventory_sha256=membership["prior_verified_inventory_sha256"], manifest_sha256=manifest_hash,
                 dependencies=dict(python=platform.python_version(), numpy=np.__version__,
                                   scipy=scipy.__version__, h5py=h5py.__version__),
                 rule_sha256={name: digest(Path(__file__).with_name(name)) for name in (
                     Path(__file__).name, "recheck_dr_train_channel_eight.py", "dr_train_validate_manifest.py")},
                 batch_size=BATCH_SIZE)
    context = private / "run.json"
    if context.exists():
        if read_json(context) != stamp:
            raise ValueError("Prior checkpoints have a different input, environment or validation rule")
    else:
        write_json(context, stamp)

    with ZipFile(archive_path) as archive:
        members = {member.filename: member.header_offset for member in archive.infolist()}
        eligible = [row for row in read_rows(manifest) if not row["blockers"]]
        if len(eligible) != membership["overall"]["eligible_archive_membership"] or len({identity(row) for row in eligible}) != len(eligible):
            raise ValueError("Canonical cohort membership changed")
        eligible.sort(key=lambda row: min(members[name] for name in row["accelerometer_files"].values()))
        results = []
        for start in range(0, len(eligible), BATCH_SIZE):
            stop = min(start + BATCH_SIZE, len(eligible))
            checkpoint = private / f"batch_{start:05d}.json"
            if checkpoint.exists():
                batch = read_json(checkpoint)
            else:
                jobs = []
                for i in range(start, stop):
                    row = eligible[i]
                    names = {**row["accelerometer_files"], "gps": row["gps_file"]}
                    jobs.extend((members[name], i, channel, name) for channel, name in names.items())
                batch = derive(jobs, eligible, archive)
                write_json(checkpoint, batch)
            if [tuple(row["identity"]) for row in batch] != [identity(row) for row in eligible[start:stop]]:
                raise ValueError("Checkpoint contains different traversal identities")
            results.extend(batch)
            print(f"Waveform QC complete for {stop}/{len(eligible)} traversals", flush=True)

    after = archive_path.stat()
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ValueError("Archive changed during the run")
    stamp.pop("archive")
    stamp.pop("mtime_ns")
    report = dict(**stamp, publisher_md5=ARCHIVE_MD5, archive_membership_eligible=len(eligible),
                  scope="Original waveform dimensions, finite values and minimum 256 samples. GPS shape, bounds and time checked. No label or signal-quality claims.",
                  **summarize(results))
    write_json(output / "numeric_qc_summary.json", report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.manifest, args.output)
