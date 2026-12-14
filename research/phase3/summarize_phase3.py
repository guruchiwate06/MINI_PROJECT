"""Verify released Phase III counts and render reproducible aggregate-only figures."""

from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PINNED = HERE.parents[1] / "model_training" / "rail_care" / "evidence" / "dr_train_phase2_archive"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def matches_source_fingerprint(path, expected):
    # Windows runs record worktree bytes. The tracked source uses LF.
    content = path.read_bytes().replace(b"\r\n", b"\n")
    return expected in {hashlib.sha256(raw).hexdigest() for raw in (content, content.replace(b"\n", b"\r\n"))}


def verify(root):
    phase2 = read(PINNED / "numeric_qc_summary.json")
    membership = read(PINNED / "publisher_pass_eligibility.json")
    audit = read(PINNED / "maintenance_linkage_audit.json")
    expected = phase2["overall"]["numeric_qc_pass"]
    candidates = membership["overall"]["passes"]
    structural = candidates - phase2["archive_membership_eligible"]
    total_review = phase2["overall"]["review"]
    by_vehicle = {name: value["numeric_qc_pass"] for name, value in phase2["vehicles"].items()}
    source_dir = PINNED.parents[1]
    region4 = sum(r.get("numeric_qc_pass", 0) for r in phase2["regions"] if r["region"] == 4)
    counts = {
        "publisher_candidates": candidates,
        "structural_exclusions": structural,
        "numeric_review": total_review,
        "level1_numeric": expected,
        "level1_region4": region4,
        "possible_directional_geometry": expected - region4,
    }
    check(sum(by_vehicle.values()) == expected, "Phase II vehicle counts")
    schedule_path = root / "schedule_register.json"
    if schedule_path.is_file():
        schedule = read(schedule_path)
        reference = audit["tally_reconciliation"]
        check(schedule["raw_rows"] == reference["raw_csv_rows"]
              and schedule["distinct_schedule_records"] == reference["exact_stripped_unique_rows"]
              and sum(schedule["status_counts"].values()) == schedule["distinct_schedule_records"],
              "Schedule dispositions")
        check(schedule["source_sha256"] == audit["inputs"]["track_logs_csv_sha256"]
              and schedule["eligible_completed_work_rows"] == schedule["eligible_negative_windows"] == 0,
              "Schedule provenance and outcome gate")
    coverage_path = root / "beechview_coverage.json"
    if coverage_path.is_file():
        coverage = read(coverage_path)
        verify_coverage = {(x["vehicle"], x["scope"]):
                           x["before"] + x["closed"] + x["after_reopening"] for x in coverage["counts"]}
        check(len(coverage["counts"]) == len(verify_coverage) == 4, "Beechview unique scope rows")
        for vehicle, count in by_vehicle.items():
            check(verify_coverage[vehicle, "all_regions"] == count, "Beechview all-region coverage")
            track4 = next(r for r in phase2["regions"] if r["region"] == 4 and r["vehicle"] == vehicle)
            check(verify_coverage[vehicle, "region4"] == track4["numeric_qc_pass"], "Beechview Region 4 coverage")
        check(coverage["publisher_manifest_sha256"] == membership["local_manifest_sha256"],
              "Beechview membership fingerprint")
        check(coverage["published_date_max"] < coverage["reopening_service_boundary"]
              and all(x["after_reopening"] == 0 for x in coverage["counts"]),
              "Beechview post-reopening availability")
    stages = {"pilot": read(root / "waveform_pilot.json")}
    if (root / "waveform_full.json").is_file():
        stages["full"] = read(root / "waveform_full.json")
    for mode, stage in stages.items():
        g = stage["geometry_screen"]
        felt = stage["feature_traversals"]
        check(stage["mode"] == mode and stage["level1_eligible"] == expected, "Waveform stage")
        check(stage["accepted_by_vehicle"] == by_vehicle, "Waveform vehicle counts")
        check(stage["phase2_candidates"] == candidates and stage["structural_exclusions"] == structural
              and stage["numeric_review"] == total_review and stage["region4_level1"] == region4,
              "Waveform published cohort")
        check(felt == sum(g.values()) == sum(r["n"] for r in stage["feature_by_vehicle_region"]),
              "Waveform processed denominators")
        check(g.get("route_supported", 0) == stage["level2_route_gps_supported"], "Route support counts")
        check(stage["level2_waveform_position_supported"] == 0 and stage["level3_eligible"] == 0, "Eligibility gates")
        check(stage["publisher_manifest_sha256"] == phase2["manifest_sha256"], "Membership fingerprint")
        check(stage["publisher_archive_md5"] == phase2["publisher_md5"], "Archive fingerprint")
        check(matches_source_fingerprint(source_dir / "run_phase3_waveforms.py",
                                         stage["run_fingerprint"]["runner_sha256"]), "Waveform runner fingerprint")
        check(stage["level2_synchronized_interchannel_supported"] == 0, "Synchronization eligibility")
        expected_waveforms = sum(r["n"] * (5 if r["vehicle"] == "LRV4306" else 8) for r in stage["feature_by_vehicle_region"])
        check(stage["feature_waveforms"] == expected_waveforms, "Channel accounting")
        if mode == "full":
            expected_cells = {(r["vehicle"], r["region"]): r.get("numeric_qc_pass", 0) for r in phase2["regions"]}
            actual_cells = {(r["vehicle"], r["region"]): r["n"] for r in stage["feature_by_vehicle_region"]}
            check(felt == expected and g["no_directional_layout"] == region4
                  and expected_cells == actual_cells, "Full-cohort geographic coverage")
            for key in ("runner_sha256", "qc_checkpoint_tree_sha256", "publisher_manifest_sha256", "bands"):
                check(stage["run_fingerprint"][key] == stages["pilot"]["run_fingerprint"][key], f"Pilot/full mismatch on {key}")
    label_path = root / "label_free.json"
    label = read(label_path) if label_path.is_file() else None
    duplicate_path = root / "duplicate_audit.json"
    if duplicate_path.is_file():
        duplicate = read(duplicate_path)
        waveform_full = stages["full"]
        full_bytes = (root / "waveform_full.json").read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(full_bytes).hexdigest() == duplicate["feature_aggregate_sha256"],
              "Duplicate audit input fingerprint")
        check(matches_source_fingerprint(source_dir / "run_phase3_duplicate_audit.py",
                                         duplicate["analysis_script_sha256"]), "Duplicate audit source fingerprint")
        check(duplicate["duplicate_traversals"] == waveform_full["traversals_with_decoded_duplicates"]
              and duplicate["decoded_duplicate_groups"] == waveform_full["decoded_exact_duplicate_groups"]
              and sum(duplicate["duplicate_traversals_by_vehicle"].values()) == duplicate["duplicate_traversals"],
              "Decoded duplicate counts")
    if label:
        check("full" in stages, "Label-free benchmark requires completed waveform coverage")
        check(expected == label["full_feature_traversals"] ==
              sum(label[key] for key in ("duplicate_exclusions", "common_feature_traversals", "invalid_common_feature_support")),
              "Benchmark exclusions and eligible denominators")
        content = (root / "waveform_full.json").read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(content).hexdigest() == label["feature_aggregate_sha256"], "Extracted evidence fingerprint")
        check(matches_source_fingerprint(source_dir / "run_phase3_label_free.py", label["analysis_sha256"]),
              "Benchmark evaluator fingerprint")
        for split, record in label["splits"].items():
            if record["status"] == "estimated":
                check(0 < record["train_traversals"] + record["test_traversals"] <= label["common_feature_traversals"],
                      f"Denominator in {split}")
                for method in record["methods"].values():
                    for variant in method["variants"].values():
                        rho = variant["spearman"]
                        check(rho is None or -1 <= rho <= 1, "Rank statistic bounds")
                        check(0 <= variant["top_decile_soft_overlap"] <= 1 + 1e-12, "Top decile bound")
    counts["maintenance_eligible"] = audit["linkage_classification"]["explicit_historically_verified_work_linkage_rows"]
    return counts, stages, label


def tables(output, counts, stages, label):
    with (output / "eligibility.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["measurement", "count"])
        writer.writerows(counts.items())
        for name, stage in stages.items():
            for key in ("feature_traversals", "feature_waveforms", "level2_route_gps_supported",
                        "level2_waveform_position_supported", "level2_synchronized_interchannel_supported"):
                writer.writerow([f"{name}_{key}", stage[key]])
    if label is None:
        return
    with (output / "ranking_stability.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "fit_traversals", "test_traversals", "test_dates", "method", "perturbation",
                         "spearman", "spearman_ci95_date_low", "spearman_ci95_date_high",
                         "spearman_ci95_week_low", "spearman_ci95_week_high", "top_decile_overlap"])
        for split, entry in label["splits"].items():
            for name, result in entry.get("methods", {}).items():
                for stress, values in result["variants"].items():
                    bounds = values["spearman_ci95_date_blocks"] or (None, None)
                    week_bounds = values["spearman_ci95_week_blocks"] or (None, None)
                    writer.writerow([split, entry["train_traversals"], entry["test_traversals"],
                                     entry["test_dates"], name, stress, values["spearman"], *bounds,
                                     *week_bounds, values["top_decile_soft_overlap"]])


def figures(output, stages, label):
    stage = stages.get("full", stages["pilot"])
    series = [m for m in stage["feature_quantiles_by_mount"] if m["mount"] == "front_cabinet"]
    fig, ax = plt.subplots(figsize=(6.3, 2.4), layout="constrained")
    for i, entry in enumerate(series):
        low, median, high = entry["features"]["samples_over_gps_seconds"]["p05_p50_p95"]
        ax.errorbar(median, i, xerr=[[median - low], [high - median]],
                    fmt="o", capsize=4, color="#007780")
    ax.axvline(1600, color="#bb593b", linewidth=1.2, linestyle="--", label="Descriptor nominal rate")
    ax.set(yticks=range(len(series)), yticklabels=[m["vehicle"] for m in series],
           xlabel="Waveform sample count / GPS duration (samples/s)")
    ax.set_title(f"DR-Train front cabinet · {stage['mode']} cohort, median and 5th–95th percentiles",
                 loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    prefix = "pilot_" if stage["mode"] == "pilot" else ""
    fig.savefig(output / f"{prefix}sample_count_to_gps_duration.png", dpi=220)
    plt.close(fig)
    if label is None:
        return
    comparisons = [(name.removeprefix("time_"), item) for name, item in label["splits"].items()
                   if name.startswith("time_LRV") and item["status"] == "estimated"]
    if not comparisons:
        return
    names = list(comparisons[0][1]["methods"])
    variants = ["short_windows", "resampled", "noise", "missing_rear"]
    fig, axes = plt.subplots(1, len(comparisons), squeeze=False, layout="constrained", figsize=(8.3, 3.2))
    for ax, (vehicle, entry) in zip(axes[0], comparisons):
        grid = np.array([[entry["methods"].get(name, {}).get("variants", {}).get(variant, {}).get(
            "spearman", np.nan) for variant in variants] for name in names], dtype=float)
        palette = plt.colormaps["viridis"].with_extremes(bad="#eceff1")
        picture = ax.imshow(grid, cmap=palette, interpolation="nearest", vmin=-1, vmax=1, aspect="auto")
        ax.set(xticks=range(len(variants)),
               xticklabels=["short PSD window", "resampled PSD", "noise", "missing rear"],
               yticks=range(len(names)), yticklabels=[n.replace("_", " ").replace("pca", "PCA") for n in names],
               title=f"{vehicle} · {entry['test_traversals']:,} held-out passes")
        ax.tick_params(axis="x", labelrotation=35, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        for y, row in enumerate(grid):
            for x, item in enumerate(row):
                ax.text(x, y, "—" if np.isnan(item) else f"{item:.2f}",
                        color="black" if np.isnan(item) or item > 0.25 else "white",
                        ha="center", va="center", fontsize=8)
    fig.colorbar(picture, ax=list(axes[0]), label="Spearman rank agreement", shrink=0.8)
    fig.savefig(output / "ranking_stability.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence")
    parser.add_argument("--output", type=Path, default=HERE / "generated")
    parser.add_argument("--require-full", action="store_true")
    args = parser.parse_args()
    counts, stages, label = verify(args.evidence)
    if args.require_full:
        check("full" in stages and label is not None, "Full extraction and benchmark aggregates required")
    args.output.mkdir(parents=True, exist_ok=True)
    tables(args.output, counts, stages, label)
    figures(args.output, stages, label)
    print(json.dumps({"waveform_stages_verified": list(stages), "label_free_verified": label is not None,
                      "eligibility": counts}, indent=2))
