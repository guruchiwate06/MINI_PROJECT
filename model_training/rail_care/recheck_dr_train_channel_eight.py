"""Recheck previously failed LRV4313 channel-eight waveforms in the canonical ZIP."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from scipy.io.matlab import MatReadError

from dr_train_canonical_inventory import ARCHIVE_BYTES
from dr_train_validate_manifest import load_numeric

PRIOR_MANIFEST_SHA256 = "ce961d06ce59f2281957a56d24e63aa2b207859d06e53712bfcc50fbfba3e9b2"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def identity(row):
    return tuple(row[key] for key in ("canonical_vehicle", "date", "seq_a", "seq_b", "region", "direction"))


def classify(payload):
    try:
        signal = load_numeric(BytesIO(payload), "save_var")
    except KeyError:
        return "missing_save_var", None
    except ValueError as error:
        if str(error) == "nonfinite or nonnumeric payload":
            return "nonfinite_or_nonnumeric", None
        return "mat_value_error", None
    except (OSError, MatReadError, TypeError, IndexError, OverflowError) as error:
        return f"mat_{type(error).__name__}", None

    if signal.ndim not in (1, 2) or (signal.ndim == 2 and min(signal.shape) != 1) or signal.size < 256:
        return "invalid_waveform_shape_or_length", list(signal.shape)
    return "numeric_qc_pass", list(signal.shape)


def run(archive, manifest, eligibility, prior_manifest, prior_qc, output):
    if output.exists():
        raise FileExistsError(f"Choose fresh output: {output}")
    audit = json.loads(eligibility.read_text(encoding="utf-8"))
    if (archive.stat().st_size != ARCHIVE_BYTES or audit["local_manifest_sha256"] != digest(manifest)
            or digest(prior_manifest) != PRIOR_MANIFEST_SHA256):
        raise ValueError("Archive membership and original manifest pins must match")
    canonical = {identity(row): row for row in read_rows(manifest)}
    old = {identity(row): row for row in read_rows(prior_manifest)}
    audit_rows = read_rows(prior_qc)
    original = [row for row in audit_rows if row["validation_status"] == "review"]
    if (len(audit_rows) != 1380 or len({identity(row) for row in audit_rows}) != 1380 or len(original) != 46):
        raise ValueError("Unexpected previous numeric QC scope")

    outcomes, shapes = Counter(), Counter()
    with ZipFile(archive) as source:
        for row in original:
            if (row["canonical_vehicle"] != "LRV4313" or row["blockers"] != ["waveform_decode_or_integrity_error"]
                    or set(row["signal_samples"]) != {str(i) for i in range(1, 8)} or not row["gps_duration_seconds"]):
                raise ValueError("Previous channel-eight-only failure description does not match")
            key = identity(row)
            member = canonical[key]
            if "8" not in member["accelerometer_files"]:
                outcomes["missing_or_ambiguous_canonical_channel_eight"] += 1
                continue
            name = member["accelerometer_files"]["8"]
            if PurePosixPath(name.replace("\\", "/")).name != Path(old[key]["accelerometer_files"]["8"]).name:
                outcomes["channel_eight_member_identity_changed"] += 1
                continue
            # ZipFile.read checks the member CRC and uses no extraction path.
            reason, shape = classify(source.read(name))
            outcomes[reason] += 1
            if shape is not None:
                shapes["x".join(map(str, shape))] += 1

    info = dict(
        rechecked_traversals=len(original), prior_numeric_qc_pass=1334,
        rechecked_channel=8, rechecked_vehicle="LRV4313", outcomes=dict(sorted(outcomes.items())),
        numeric_shape_counts=dict(sorted(shapes.items())),
        prior_manifest_sha256=PRIOR_MANIFEST_SHA256, prior_qc_sha256=digest(prior_qc),
        canonical_manifest_sha256=audit["local_manifest_sha256"],
        source_script_sha256=digest(Path(__file__)),
        scope="Original matched member check only. Prior channel 1-7 and GPS outcomes retained. No new maintenance labels.",
    )
    with output.open("x", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--eligibility", type=Path, required=True)
    parser.add_argument("--prior-manifest", type=Path, required=True)
    parser.add_argument("--prior-qc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.manifest, args.eligibility, args.prior_manifest, args.prior_qc, args.output)
