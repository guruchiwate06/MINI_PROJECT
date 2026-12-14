"""Run the frozen CITEF endpoint for the first publisher file only."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json

import run_citef_interval_pilot as frozen

FIRST = "Run_40kmh_E2toE1.mat"


def run(data, output):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    path = data / FIRST
    size, md5 = frozen.FILES[FIRST]
    if path.stat().st_size != size or frozen.file_digest(path, "md5") != md5:
        raise ValueError(f"Publisher size/checksum mismatch: {FIRST}")
    rms, qc = frozen.rms_by_metre(frozen.arrays(path))
    rows = [dict(run=path.stem, interval=name, **frozen.contrast(rms, *bounds))
            for name, bounds in frozen.INTERVALS.items()]
    output.mkdir(parents=True)
    contrasts = output / "contrasts.csv"
    with contrasts.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    protocol = dict(
        record=frozen.RECORD, reference=frozen.REFERENCE,
        scope="First publisher-ordered file only, measured against the frozen all-file endpoint.",
        endpoint="Target median dynamic RMS / geometric mean of paired flank medians",
        fixed_intervals_m=frozen.INTERVALS, flank_guard_m=frozen.GUARD_M,
        input_qc={FIRST: dict(bytes=size, publisher_md5=md5, **qc)},
        runner_sha256=frozen.file_digest(Path(__file__)),
        parent_runner_sha256=frozen.file_digest(Path(frozen.__file__)),
        outputs={contrasts.name: frozen.file_digest(contrasts)},
    )
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
