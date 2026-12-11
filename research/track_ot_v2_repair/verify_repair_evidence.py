"""Verify repair reports from aggregate exports and the locked selections."""

from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json

import pandas as pd


def checksums(path):
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    return {hashlib.sha256(blob).hexdigest() for blob in (lf, lf.replace(b"\n", b"\r\n"))}


def check(dir_path, filename):
    manifest = json.loads((dir_path / filename).read_text(encoding="utf-8"))
    if set(manifest["files"]) != {p.name for p in dir_path.glob("*.csv")}:
        raise ValueError(f"Unexpected aggregate artifacts in {dir_path}")
    for name, value in manifest["files"].items():
        if value not in checksums(dir_path / name):
            raise ValueError(f"Digest mismatch for {name}")
    return manifest


def verify(root):
    dev = root / "development"
    dev_file = "repair_freeze.json"
    lock = check(dev, dev_file)
    if lock["part"] != "validation":
        raise ValueError("Nondevelopment freeze")
    audit = pd.read_csv(dev / "alignment_audit.csv")
    if len(audit) != 9 or audit[["fold", "seed"]].duplicated().any():
        raise ValueError("Missing fold-seed development fits")
    curves = pd.read_csv(dev / "learning_curves.csv")
    common = curves.loc[curves.fit.isin(["compact_bce", "compact_weighted", "historical_bce",
                                         "historical_weighted"]) & curves.epoch.eq(8)]
    if len(common) != 36 or common[["fold", "seed", "fit"]].duplicated().any():
        raise ValueError("Incomplete factorial table")
    if (root / "fusion").exists():
        fusion = check(root / "fusion", "fusion.json")
        if fusion["part"] != "validation" or fusion["choice"] != lock["choice"]:
            raise ValueError("OOF evidence uses a different selection")
    if (root / "heldout").exists():
        test = check(root / "heldout", "heldout_repair.json")
        if (test["part"] != "test" or test["freeze_sha256"] not in checksums(dev / dev_file)
                or test["choice"] != lock["choice"] or test["fingerprint"] != lock["fingerprint"]):
            raise ValueError("Retrospective replay differs from the development lock")
        heldout = pd.read_csv(root / "heldout" / "summary.csv")
        main = heldout.query("grid_m==5 and origin_m==0 and passes==1 and budget==3 and tolerance_m==5")
        for arm, values in (("archive_local_then_smooth", (44, 44)), ("original_v2", (36, 42))):
            actual = main.loc[main.arm.eq(arm)].set_index("selector")
            if tuple(actual.loc[["greedy", "exact"], "hits"]) != values or not actual.referrals.eq(81).all():
                raise ValueError(f"Historical comparator mismatch at {arm}")
        pairs = pd.read_csv(root / "heldout" / "paired_primary.csv")
        cols = ["both", "method_only", "reference_only", "neither"]
        if not pairs.groupby(["arm", "selector"])[cols].sum().sum(axis=1).eq(81).all():
            raise ValueError("Incomplete paired opportunity accounting")
    print("Verified repair experiment manifests and aggregate comparisons")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
