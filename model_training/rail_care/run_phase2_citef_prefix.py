"""Run the frozen CITEF experiment on the first two publisher-ordered files."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json

import run_citef_interval_pilot as frozen
from run_phase2_citef_checkpoint import FIRST

PREFIX = (FIRST, "Run_50kmh_E1toE2.mat")


def run(data, output, first_evidence):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    rows, input_qc = [], {}
    for name in PREFIX:
        path = data / name
        size, md5 = frozen.FILES[name]
        if path.stat().st_size != size or frozen.file_digest(path, "md5") != md5:
            raise ValueError(f"Publisher size/checksum mismatch: {name}")
        rms, qc = frozen.rms_by_metre(frozen.arrays(path))
        rows.extend(dict(run=path.stem, interval=label, **frozen.contrast(rms, *bounds))
                    for label, bounds in frozen.INTERVALS.items())
        input_qc[name] = dict(bytes=size, publisher_md5=md5, **qc)

    with first_evidence.open(encoding="utf-8", newline="") as handle:
        original = list(csv.DictReader(handle))
    rendered = [{key: "" if value is None else str(value) for key, value in row.items()}
                for row in rows[:len(frozen.INTERVALS)]]
    if rendered != original:
        raise ValueError("The first two cells differ from the released 40 km/h checkpoint")

    output.mkdir(parents=True)
    contrasts = output / "contrasts.csv"
    with contrasts.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    protocol = dict(
        record=frozen.RECORD, reference=frozen.REFERENCE,
        scope="Fixed publisher-order prefix of the frozen four-file pilot.",
        first_checkpoint_sha256=frozen.file_digest(first_evidence),
        endpoint="Target median dynamic RMS / geometric mean of paired flank medians",
        fixed_intervals_m=frozen.INTERVALS, flank_guard_m=frozen.GUARD_M,
        input_qc=input_qc, runner_sha256=frozen.file_digest(Path(__file__)),
        parent_runner_sha256=frozen.file_digest(Path(frozen.__file__)),
        outputs={contrasts.name: frozen.file_digest(contrasts)},
    )
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-evidence", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output, args.first_evidence)
