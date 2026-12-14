"""Check an aggregate GitHub handoff without using predictions or raw data."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import pandas as pd


def hash_text(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return {hashlib.sha256(item).hexdigest() for item in (data, data.replace(b"\n", b"\r\n"))}


def load(directory, name):
    path = directory / name
    manifest = json.loads(path.read_text(encoding="utf-8"))
    exports = {p.name for p in directory.glob("*.csv")}
    if set(manifest["outputs"]) != exports:
        raise ValueError(f"Unexpected aggregate export set in {directory}")
    for name, digest in manifest["outputs"].items():
        if digest not in hash_text(directory / name):
            raise ValueError(f"Manifest checksum does not match {directory / name}")
    return path, manifest


def verify(evidence):
    development = evidence / "development"
    test = evidence / "heldout"
    freeze_path, freeze = load(development, "freeze.json")
    _, heldout = load(test, "heldout.json")
    if heldout["development_freeze_sha256"] not in hash_text(freeze_path):
        raise ValueError("Held-out results are tied to a different freeze")
    for field in ("fingerprint", "challenger", "retained", "selection"):
        if freeze[field] != heldout[field]:
            raise ValueError(f"Validation and test differ on {field}")
    if freeze["part"] != "validation" or heldout["part"] != "test":
        raise ValueError("Invalid partition in result claims")
    for fit, test_fit in zip(freeze["runs"], heldout["runs"], strict=True):
        if fit != test_fit:
            raise ValueError("Held-out run changed projected fit or checkpoint identity")
    if len(heldout["runs"]) != 9 or any(len(r["checkpoints"]) != 9 for r in heldout["runs"]):
        raise ValueError("Expected 81 checkpoints from the primary temporal ladder")
    if (evidence / "physics_development").exists():
        _, supplementary = load(evidence / "physics_development", "physics_development.json")
        if (supplementary["part"] != "validation"
                or supplementary["waveform_lineage"] != freeze["fingerprint"]["waveform_lineage"]):
            raise ValueError("Supplementary physics development source differs")
    matched = pd.read_csv(test / "paired_primary.csv")
    groups = matched.groupby(["arm", "selector", "reference"], as_index=False)[
        ["both", "method_only", "reference_only", "neither"]].sum()
    if groups.iloc[:, 3:].sum(axis=1).ne(81).any():
        raise ValueError("Unmatched primary site opportunities")
    summary = pd.read_csv(test / "summary.csv")
    primary = summary.loc[summary.origin_m.eq(0) & summary.grid_m.eq(5) & summary.passes.eq(1)
                          & summary.budget.eq(3) & summary.tolerance_m.eq(5)]
    if len(primary) != 2 * primary.arm.nunique() or not primary.referrals.eq(81).all():
        raise ValueError("A method has an incomplete primary referral workload")
    hits = primary.set_index(["arm", "selector"]).hits
    for row in groups.itertuples(index=False):
        if (row.both + row.method_only != hits[row.arm, row.selector]
                or row.both + row.reference_only != hits[row.reference, row.selector]):
            raise ValueError("Paired counts disagree with fixed-workload summary")
    print(f"Verified {len(heldout['runs'])} fold and seed pairs and {primary.arm.nunique()} held-out arms")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    verify(parser.parse_args().evidence)
