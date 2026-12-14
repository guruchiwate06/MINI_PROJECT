"""Verify the Phase II release and regenerate site and workload tables."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
import csv
import hashlib
import json
import math
import subprocess

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "research/phase2"
EVIDENCE = ROOT / "model_training/rail_care/evidence"
TRAINING = ROOT / "model_training"
BASE = "6aa0317999dbce3411c469cca811c91c83d2ef7f"
REQUIRED = ("phase2_site_balance", "phase2_uncertainty")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path, expected):
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    if expected not in {hashlib.sha256(content).hexdigest() for content in (raw, lf, lf.replace(b"\n", b"\r\n"))}:
        raise ValueError(f"SHA-256 mismatch for {path}")


def group_key(row):
    return (row["arm"], int(row["budget"]), float(row["tolerance_m"]))


def audit_citef():
    seen = []
    for directory, expected_rows in (("phase2_citef_first", 2), ("phase2_citef_prefix", 4),
                                     ("citef_interval_pilot", 8)):
        folder = EVIDENCE / directory
        if not folder.exists():
            continue
        protocol = read_json(folder / "protocol.json")
        path = folder / "contrasts.csv"
        verify(path, protocol["outputs"]["contrasts.csv"])
        rows = read_csv(path)
        if len(rows) != expected_rows or len(protocol["input_qc"]) != expected_rows // 2:
            raise ValueError(f"CITEF pair or file count mismatch in {directory}")
        if rows[:len(seen)] != seen:
            raise ValueError(f"CITEF published overlap differs in {directory}")
        seen = rows
        for row in rows:
            if row["status"] == "verified":
                fields = ("target_metres", "flank_left_metres", "flank_right_metres")
                if any(row[key] != row["expected_metres"] for key in fields):
                    raise ValueError(f"CITEF support mismatch in {directory}, {row['run']}")
                target, left, right = [float(row[r]) for r in ("target_rms", "flank_left_rms", "flank_right_rms")]
                if not math.isclose(target / math.sqrt(left * right), float(row["target_to_flank_ratio"])):
                    raise ValueError(f"CITEF contrast mismatch in {directory}, {row['run']}")
    return len(seen)


def audit_citef_wavelength():
    previous = []
    archives = (("phase2_citef_wavelength_prefix", "phase2_citef_prefix"),
                ("phase2_citef_wavelength_full", "citef_interval_pilot"))
    for spectral, broadband in archives:
        folder = EVIDENCE / spectral
        if not folder.is_dir():
            continue
        protocol = read_json(folder / "protocol.json")
        path = folder / "spatial_contrasts.csv"
        verify(path, protocol["outputs"][path.name])
        verify(EVIDENCE.parent / "run_phase2_citef_wavelength.py", protocol["runner_sha256"])
        source = read_json(EVIDENCE / broadband / "protocol.json")["input_qc"]
        if protocol["input_qc"] != source:
            raise ValueError("CITEF broadband and spectral provenance differ")
        rows = read_csv(path)
        expected = set(product((name.removesuffix(".mat") for name in source),
                               protocol["reference_m"], protocol["bands_mm"]))
        observed = {(r["run"], r["interval"], r["band"]) for r in rows}
        if len(rows) != len(expected) or observed != expected or rows[:len(previous)] != previous:
            raise ValueError("Incomplete or inconsistent CITEF wavelength comparison")
        for row in rows:
            if row["status"] == "verified":
                fields = ("target_amplitude", "flank_left_amplitude", "flank_right_amplitude")
                target, left, right = [float(row[key]) for key in fields]
                if not math.isclose(target / math.sqrt(left * right), float(row["target_to_flank_ratio"])):
                    raise ValueError("Invalid CITEF wavelength ratio")
        previous = rows
    return len(previous)


def audit():
    folders = [EVIDENCE / label for label in REQUIRED]
    runner_names = ("run_phase2_site_balance.py", "run_phase2_uncertainty.py")
    for folder, runner_name in zip(folders, runner_names, strict=True):
        protocol = read_json(folder / "protocol.json")
        verify(EVIDENCE.parent / runner_name, protocol["runner_sha256"])
        for name, digest in protocol["outputs"].items():
            verify(folder / name, digest)
    h = EVIDENCE / REQUIRED[0]
    lists = defaultdict(list)
    for row in read_csv(h / "by_list.csv"):
        lists[group_key(row)].append(row)
    sites = defaultdict(list)
    for row in read_csv(h / "by_site.csv"):
        sites[group_key(row)].append(row)
    summary = read_csv(h / "summary.csv")
    if len(summary) != 60 or len(sites) != 60 or len(lists) != 60:
        raise ValueError("Incomplete factorial objective replay")
    for row in summary:
        key = group_key(row)
        batch = lists[key]
        distinct = {(r["fold"], r["run_id"], r["site_id"]) for r in sites[key]}
        if (len(batch) != 9 or len(distinct) != 27 or len(sites[key]) != 27
                or sum(int(r["matched"]) for r in sites[key]) != int(row["matches"])):
            raise ValueError(f"Physical opportunity mismatch for {key}")
        for field in ("matches", "referrals", "covered_sites"):
            if sum(int(r[field]) for r in batch) != int(row[field]):
                raise ValueError(f"{field} aggregate mismatch for {key}")
    i = EVIDENCE / REQUIRED[1]
    worlds = defaultdict(list)
    for row in read_csv(i / "by_layout.csv"):
        worlds[row["layout"], row["condition"], row["arm"]].append(row)
    i_summary = read_csv(i / "summary.csv")
    if len(i_summary) != 30 or len(worlds) != 30:
        raise ValueError("Incomplete synthetic uncertainty table")
    for row in i_summary:
        batch = worlds[row["layout"], row["condition"], row["arm"]]
        if len(batch) != 60 or {int(r["seed"]) for r in batch} != set(range(60)):
            raise ValueError("Unexpected synthetic seed set")
        for field, field_output in (("mean_matches", "mean_matches"), ("worst_matches", "mean_worst_matches")):
            if not math.isclose(mean(float(r[field]) for r in batch), float(row[field_output]), abs_tol=1e-12):
                raise ValueError(f"Incorrect synthetic aggregate {row}")
    citef_cells = audit_citef()
    wavelength_cells = audit_citef_wavelength()
    camera_qc = EVIDENCE / "phase2_camera_pilot/staging_qc.json"
    if camera_qc.is_file():
        captured = read_json(camera_qc)
        verify(EVIDENCE.parent / "stage_phase2_camera_pilot.py", captured["staging_script_sha256"])
        verify(TRAINING / "artifacts/railvivid_v1/frames.csv", captured["source_manifest_sha256"])
        if (sum(group["frames"] for group in captured["counts"]) != captured["unique_frames"]
                or captured["unique_frames"] != 2 * captured["train_runs"]):
            raise ValueError("Unexpected camera sample size")
    print(f"Verified {len(summary)} objective settings, {len(i_summary)} synthetic settings, "
          f"{citef_cells} CITEF broadband cells and {wavelength_cells} spectral cells")
    return sites


def site_statistics(sites):
    arms = ("unweighted", "class_balanced", "site_balanced", "archived_rf")
    h = EVIDENCE / REQUIRED[0]
    ap = defaultdict(list)
    for row in read_csv(h / "window_ap.csv"):
        ap[row["arm"]].append(float(row["average_precision"]))
    counts = {}
    per_site = defaultdict(dict)
    for arm in arms:
        group = sites[arm, 3, 5.0]
        counts[arm] = sum(int(r["matched"]) for r in group)
        counts_by_site = Counter()
        for row in group:
            counts_by_site[row["fold"], row["site_id"]] += int(row["matched"])
        for key, matches in counts_by_site.items():
            per_site[key][arm] = matches
    rows = [dict(arm=arm, matches=counts[arm], opportunities=27, mean_fold_ap=mean(ap[arm])) for arm in arms]
    write_csv(REPORTS / "site_balance_primary.csv", rows)
    rows = [dict(fold=fold, site_id=site, opportunities=3, **per_site[fold, site])
            for fold, site in sorted(per_site)]
    write_csv(REPORTS / "site_balance_primary_by_site.csv", rows)


def workloads():
    path = EVIDENCE / "frozen_workload_available" / "summary.csv"
    verify(path, read_json(path.with_name("protocol.json"))["outputs"]["summary.csv"])
    entries = []
    for row in read_csv(path):
        if float(row["tolerance_m"]) != 5:
            continue
        lists = int(row["lists"])
        entries.append(dict(partner=row["partner"], arm=row["arm"], passes=int(row["passes"]), budget=int(row["budget"]),
                            acquired_km=float(row["mean_acquired_support_km"]),
                            visits=int(row["referrals"]) / lists, matches=int(row["matches"]) / lists))

    def dominates(candidate, other):
        keys = ("acquired_km", "visits")
        return (candidate["matches"] >= other["matches"] and all(candidate[k] <= other[k] for k in keys)
                and (candidate["matches"] > other["matches"] or any(candidate[k] < other[k] for k in keys)))

    for row in entries:
        row["pareto"] = int(not any(dominates(candidate, row) for candidate in entries))
        for cost, suffix in ((0.1, "acquisition_weighted"), (0.5, "balanced"), (2.0, "visit_weighted")):
            row[f"efficiency_{suffix}"] = row["matches"] / (row["acquired_km"] + cost * row["visits"])
    write_csv(REPORTS / "resource_scenarios.csv", entries)


def inventory():
    output = subprocess.check_output(["git", "ls-tree", "-rlz", BASE], cwd=ROOT).decode("utf-8")
    rows = []
    for entry in output.strip("\0").split("\0"):
        payload, path = entry.split("\t", maxsplit=1)
        _, kind, blob, size = payload.split()
        rows.append(dict(parent_commit=BASE, path=path, object_type=kind, git_blob=blob, git_bytes=size))
    write_csv(REPORTS / "EVIDENCE_INVENTORY.csv", rows)

    path = TRAINING / "followup/fixed_referral_complementarity_evidence/protocol.json"
    rows = []
    for pin in read_json(path)["prediction_inputs"]:
        base = TRAINING / "artifacts" / pin["path"]
        files = [base / "validation_predictions.csv", base / "evaluations/test_clean/predictions.csv",
                 base / "evaluations/test_clean/metrics.json"]
        checks = (pin["validation_sha256"], pin["test_published_sha256"], pin["metrics_published_sha256"])
        status = "VERIFIED_COMPLETE"
        try:
            for artifact, digest in zip(files, checks, strict=True):
                verify(artifact, digest)
        except FileNotFoundError:
            status = "BLOCKED_DATA"
        except ValueError:
            status = "FAILED_INTEGRITY_CHECK"
        rows.append(dict(**pin, checkout_pin_status=status))
    write_csv(REPORTS / "PREDICTION_ARTIFACT_REGISTRY.csv", rows)
    print("Historical input registry", Counter(row["checkout_pin_status"] for row in rows))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tables", action="store_true", help="Regenerate analysis tables from pinned evidence")
    args = parser.parse_args()
    sites = audit()
    if args.tables:
        site_statistics(sites)
        workloads()
        inventory()
