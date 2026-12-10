"""Restore only pinned Rail-VIVID acceleration arrays onto the training machine."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def materialize(raw, prepared, output):
    ready_path = prepared / "READY.json"
    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    if ready["schema_version"] != 1:
        raise ValueError("Expected the pinned format of the prepared dataset")
    manifest = prepared / "runs.csv"
    if sha256(manifest) != ready["artifacts"]["runs.csv"]:
        raise ValueError("The raw-run manifest differs from the pinned metadata")
    runs = pd.read_csv(manifest)
    if runs.empty or runs.run_id.duplicated().any():
        raise ValueError("Expected unique raw run names")
    if output.resolve() == prepared.resolve():
        raise ValueError("Choose a separate acceleration cache directory")
    hashes = {}
    channels = [f"Channel{i}" for i in range(1, 7)]
    for entry in runs.itertuples(index=False):
        if not re.fullmatch(r"(AtoB|BtoA)_\d+(?:\.\d+)?_\d+", entry.run_id):
            raise ValueError("Unexpected raw file name")
        name = f"runs/{entry.run_id}/acceleration.npy"
        target = output / name
        expected = ready["artifacts"][name]
        if target.exists():
            if sha256(target) != expected:
                raise ValueError(f"Existing cache differs for {entry.run_id}")
        else:
            source = raw / entry.run_id / f"{entry.run_id}.csv"
            if sha256(source) != entry.source_sha256:
                raise ValueError(f"Raw CSV differs for {entry.run_id}")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            acceleration = np.lib.format.open_memmap(
                tmp, mode="w+", dtype=np.float32, shape=(entry.rows, len(channels)))
            offset = 0
            for chunk in pd.read_csv(source, usecols=channels, chunksize=ready["preparation_config"]["chunk_rows"]):
                values = chunk[channels].to_numpy(dtype=np.float32)
                if not np.isfinite(values).all():
                    raise ValueError(f"Invalid acceleration values for {entry.run_id}")
                acceleration[offset:offset + len(values)] = values
                offset += len(values)
            acceleration.flush()
            del acceleration
            if offset != entry.rows or sha256(tmp) != expected:
                raise ValueError(f"Reconstruction differs for {entry.run_id}")
            os.replace(tmp, target)
        hashes[entry.run_id] = expected
    lineage = output / "waveform_lineage.json"
    metadata = dict(prepared_ready_sha256=sha256(ready_path), acceleration_sha256=hashes)
    temporary = lineage.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, lineage)
    print(f"Verified {len(hashes)} pinned acceleration arrays and {runs.rows.sum()} rows")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    materialize(args.raw, args.prepared, args.output)
