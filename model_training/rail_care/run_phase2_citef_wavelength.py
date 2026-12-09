"""Measure a literature-anchored spatial spectral response on CITEF."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json

import numpy as np

import run_citef_interval_pilot as frozen

DX_M = 0.004
MAX_SOURCE_GAP_M = 0.010
GRID = np.arange(0, 1, DX_M)
BANDS_MM = {"corrugation_24_34_mm": (24, 34), "comparison_40_60_mm": (40, 60)}
FREQUENCY = np.fft.rfftfreq(len(GRID), DX_M)
TAPER = np.hanning(len(GRID))


def spectrum_by_metre(raw, metres):
    distance = np.asarray(raw["Vi_pks"], dtype=float).ravel() * 1000
    acceleration = np.asarray(raw["Vi_y"], dtype=float).squeeze()
    if acceleration.shape == (2, distance.size):
        acceleration = acceleration.T
    if (acceleration.shape != (distance.size, 2) or not np.isfinite(acceleration).all()
            or not np.isfinite(distance).all() or np.any(np.diff(distance) < -1e-6)):
        raise ValueError("Expected finite paired, ordered acceleration with distance")
    positions, starts, counts = np.unique(distance, return_index=True, return_counts=True)
    values = np.add.reduceat(acceleration, starts, axis=0) / counts[:, np.newaxis]
    spectra = {name: {} for name in BANDS_MM}
    for metre in metres:
        start, stop = np.searchsorted(positions, [metre, metre + GRID[-1]])
        if start == 0 or stop >= len(positions):
            continue
        coordinates = positions[start - 1:stop + 1]
        if np.diff(coordinates).max() > MAX_SOURCE_GAP_M:
            continue
        samples = np.column_stack([np.interp(metre + GRID, coordinates, values[start - 1:stop + 1, c])
                                   for c in range(2)])
        spectrum = np.abs(np.fft.rfft((samples - samples.mean(axis=0)) * TAPER[:, None], axis=0)) ** 2
        for name, (low, high) in BANDS_MM.items():
            include = (FREQUENCY >= 1000 / high) & (FREQUENCY <= 1000 / low)
            spectra[name][metre] = float(np.sqrt(spectrum[include].sum(axis=0)).mean())
    return spectra


def required_metres():
    result = set()
    for left, right in frozen.INTERVALS.values():
        width = right - left
        result.update(range(left - frozen.GUARD_M - width, left - frozen.GUARD_M))
        result.update(range(left, right))
        result.update(range(right + frozen.GUARD_M, right + frozen.GUARD_M + width))
    return sorted(result)


def run(data, output, n_files):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    rows, inputs = [], {}
    for name in tuple(frozen.FILES)[:n_files]:
        path = data / name
        size, md5 = frozen.FILES[name]
        if path.stat().st_size != size or frozen.file_digest(path, "md5") != md5:
            raise ValueError(f"Publisher size/checksum mismatch: {name}")
        inputs[name] = dict(bytes=size, publisher_md5=md5)
        raw = frozen.arrays(path)
        _, time_qc = frozen.rms_by_metre(raw)
        inputs[name].update(time_qc)
        scores = spectrum_by_metre(raw, required_metres())
        for interval, bounds in frozen.INTERVALS.items():
            for band, amplitude in scores.items():
                contrast = frozen.contrast(amplitude, *bounds)
                rows.append(dict(run=path.stem, interval=interval, band=band,
                                 **{k.replace("_rms", "_amplitude"): v for k, v in contrast.items()}))
    output.mkdir(parents=True)
    path = output / "spatial_contrasts.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    protocol = dict(record=frozen.RECORD, reference=frozen.REFERENCE, input_qc=inputs, grid_m=DX_M,
                    source_gap_limit_m=MAX_SOURCE_GAP_M, bands_mm=BANDS_MM, reference_m=frozen.INTERVALS,
                    guard_m=frozen.GUARD_M, runner_sha256=frozen.file_digest(Path(__file__)),
                    statistic="Mean across channels of sqrt(Hann-tapered band bin power sum); arbitrary amplitude units.",
                    outputs={path.name: frozen.file_digest(path)})
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--files", type=int, choices=(2, 4), required=True)
    args = parser.parse_args()
    run(args.data, args.output, args.files)
