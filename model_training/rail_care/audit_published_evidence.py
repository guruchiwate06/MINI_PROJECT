"""Audit repository-published Rail-VIVID summaries and split metadata.

Run with Python 3.10+ from any directory. Prints aggregate JSON only.
No raw recordings, images, checkpoints or training dependencies are read.
"""
from __future__ import annotations

import bisect
from collections import Counter
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "model_training"
EVIDENCE = TRAINING / "rail_care" / "evidence"
PREPARED = TRAINING / "artifacts" / "railvivid_v1"
PARTITIONS = ("train", "validation", "test")
PRIMARY_ARM = "rf_tcn_local"
COMPARATORS = ("rf_tcn", "rf", "rf_tcn_moving_average", "rail_care", "track_ot_full")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_digest(path, expected):
    content = path.read_bytes()
    lf = content.replace(b"\r\n", b"\n")
    candidates = {"raw": content, "LF": lf, "CRLF": lf.replace(b"\n", b"\r\n")}
    for newline_mode, data in candidates.items():
        if hashlib.sha256(data).hexdigest() == expected:
            return newline_mode
    raise ValueError(f"SHA-256 mismatch for {path.relative_to(ROOT)}")


def verified_table(folder, filename, output_key="outputs"):
    protocol = read_json(folder / "protocol.json")
    return read_csv(folder / filename), verify_digest(folder / filename, protocol[output_key][filename])


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranked = [0.0] * len(values)
    start = 0
    for _, group in itertools.groupby(order, key=values.__getitem__):
        tied = list(group)
        rank = start + (len(tied) + 1) / 2
        for index in tied:
            ranked[index] = rank
        start += len(tied)
    return ranked


def spearman(left, right):
    if len(set(left)) < 2 or len(set(right)) < 2:
        return None
    return statistics.correlation(ranks(left), ranks(right))


def winners(scores):
    highest = max(scores.values())
    return sorted(arm for arm, score in scores.items() if score == highest)


def score_key(row):
    return float(row["origin_m"]), int(row["budget"]), float(row["tolerance_m"]), row["arm"]


def analyze_spatial():
    folder = EVIDENCE / "spatial_benchmark"
    protocol = read_json(folder / "protocol.json")
    summary, summary_hash = verified_table(folder, "summary.csv")
    sites, sites_hash = verified_table(folder, "by_site.csv")
    verify_digest(folder / "speed_direction.csv", protocol["outputs"]["speed_direction.csv"])
    common = {score_key(row): int(row["common_matches"]) for row in summary}
    require(len(common) == len(summary), "Duplicate spatial aggregate")
    totals = Counter()
    support = Counter()
    site_rows = set()
    primary_by_arm = {}
    for row in sites:
        key = score_key(row)
        site = (int(row["fold"]), int(row["site_id"]))
        unique = (*key, *site)
        require(unique not in site_rows, f"Duplicate per-site row: {unique}")
        site_rows.add(unique)
        matches, opportunities = int(row["matches"]), int(row["observations"])
        require(0 <= matches <= opportunities, f"Impossible site recovery: {unique}")
        totals[key] += matches
        support[key] += opportunities
        if key[:3] == (0.0, 3, 5.0):
            primary_by_arm.setdefault(row["arm"], {})[site] = (matches, opportunities)
    require(totals.keys() == common.keys(), "Spatial summary does not cover the per-site settings")
    for row in summary:
        key = score_key(row)
        require(totals[key] == common[key], f"Site matches disagree for {key}")
        require(support[key] == int(row["common_site_opportunities"]), f"Site support disagrees for {key}")

    target = primary_by_arm[PRIMARY_ARM]
    total_opportunities = sum(observations for _, observations in target.values())
    target_sum = sum(matches for matches, _ in target.values())
    covered_sites = {(int(fold), site) for fold, ids in protocol["shared_covered_sites"].items() for site in ids}
    require(target.keys() == covered_sites, "Primary sites do not match the frozen coverage set")
    effects = {}
    for arm in COMPARATORS:
        compare = primary_by_arm[arm]
        require(compare.keys() == target.keys(), f"Mismatched paired site keys for {arm}")
        require(all(compare[s][1] == target[s][1] for s in target), f"Mismatched support for {arm}")
        by_site = {site: target[site][0] - compare[site][0] for site in target}
        total_delta = sum(by_site.values())
        baseline = target_sum - total_delta
        fold_deltas = Counter()
        fold_support = Counter()
        for site, delta in by_site.items():
            fold_deltas[site[0]] += delta
            fold_support[site[0]] += target[site][1]
        effects[arm] = {
            "baseline_matches": baseline,
            "delta": total_delta,
            "delta_percentage_points": 100 * total_delta / total_opportunities,
            "baseline_relative_percent": 100 * total_delta / baseline,
            "site_wins_losses_ties": [
                sum(delta > 0 for delta in by_site.values()),
                sum(delta < 0 for delta in by_site.values()),
                sum(delta == 0 for delta in by_site.values()),
            ],
            "site_delta_sample_sd": statistics.stdev(by_site.values()),
            "fold_deltas": dict(fold_deltas),
            "drop_site_delta": {site[1]: total_delta - delta for site, delta in by_site.items()},
            "drop_fold_delta": {fold: total_delta - delta for fold, delta in fold_deltas.items()},
            "drop_fold_support": {fold: total_opportunities - n for fold, n in fold_support.items()},
        }

    arms = sorted(primary_by_arm)
    site_scores = [
        {
            "fold": fold,
            "site": site,
            "opportunities": target[(fold, site)][1],
            "matches": {arm: primary_by_arm[arm][(fold, site)][0] for arm in arms},
        }
        for fold, site in sorted(target)
    ]
    origins = protocol["origins_m"]
    stability = {}
    for budget, tolerance in itertools.product(protocol["budgets"], protocol["tolerances_m"]):
        available = [origin for origin in origins if (origin, budget, tolerance, arms[0]) in common]
        grid = {
            origin: {arm: common[(origin, budget, tolerance, arm)] for arm in arms}
            for origin in available
        }
        grid_winners = Counter(tuple(winners(scores)) for scores in grid.values())
        zero = list(grid[0.0].values())
        rho = [spearman(zero, list(grid[o].values())) for o in available if o != 0.0]
        defined = [value for value in rho if value is not None]
        stability[f"{budget}/{tolerance:g}"] = {
            "origins_evaluated": len(available),
            "origin_zero_winners": winners(grid[0.0]),
            "origin_winner_counts": {" + ".join(tied): count for tied, count in grid_winners.items()},
            "rank_correlation_vs_origin_zero_min": min(defined, default=None),
            "rank_correlation_vs_origin_zero_median": statistics.median(defined) if defined else None,
            "undefined_rank_correlations": len(rho) - len(defined),
        }
    primary_grid = {arm: [common[(o, 3, 5.0, arm)] for o in origins] for arm in arms}
    grid_deltas = {
        arm: [left - right for left, right in zip(primary_grid[PRIMARY_ARM], primary_grid[arm])]
        for arm in arms if arm != PRIMARY_ARM
    }
    return {
        "verified_hash_modes": {"summary.csv": summary_hash, "by_site.csv": sites_hash},
        "aggregate_rows": len(summary),
        "site_rows": len(sites),
        "primary_common_opportunities": total_opportunities,
        "primary_site_scores": site_scores,
        "primary_effects": effects,
        "rank_stability_by_budget_tolerance": stability,
        "primary_grid_origins": origins,
        "primary_grid_scores": primary_grid,
        "primary_grid_deltas": grid_deltas,
    }


def analyze_score_ranking():
    score_folder = TRAINING / "followup" / "rf_complementarity_evidence"
    referral_folder = TRAINING / "followup" / "fixed_referral_complementarity_evidence"
    by_score, score_hash = verified_table(score_folder, "summary.csv", "output_sha256")
    by_referral, referral_hash = verified_table(referral_folder, "summary.csv", "output_sha256")
    window_ap = {(row["partner"], row["arm"]): float(row["test_ap_mean"]) for row in by_score}
    require(len(window_ap) == len(by_score), "Duplicate window AP arm")
    results = {}
    for passes, tolerance in itertools.product((1, 2, 3), (5.0, 10.0)):
        group = {
            (row["partner"], row["arm"]): (float(row["segment_ap_mean"]), float(row["matches_mean"]))
            for row in by_referral
            if int(row["passes"]) == passes and float(row["tolerance_m"]) == tolerance
        }
        require(group.keys() == window_ap.keys(), f"Nonidentical AP and referral arms at {passes}/{tolerance}")
        names = ["/".join(arm) for arm in group]
        window = [window_ap[arm] for arm in group]
        segment = [row[0] for row in group.values()]
        matches = [row[1] for row in group.values()]
        max_window_i = window.index(max(window))
        results[f"{passes}/{tolerance:g}"] = {
            "window_ap_vs_referral_spearman": spearman(window, matches),
            "segment_ap_vs_referral_spearman": spearman(segment, matches),
            "best_window_ap": winners(dict(zip(names, window))),
            "best_window_ap_value": max(window),
            "best_window_arm_matches": matches[max_window_i],
            "best_window_arm_matches_rank": ranks([-value for value in matches])[max_window_i],
            "best_segment_ap": winners(dict(zip(names, segment))),
            "best_referrals": winners(dict(zip(names, matches))),
            "best_referrals_mean_matches": max(matches),
        }
    return {"arms": len(window_ap), "verified_hash_modes": [score_hash, referral_hash], "endpoints": results}


def analyze_permutations():
    folder = EVIDENCE / "v01_controls"
    outcomes, hash_mode = verified_table(folder, "permutation_outcomes.csv")
    scenarios = {}
    for scenario in sorted({row["scenario"] for row in outcomes}):
        rows = [row for row in outcomes if row["scenario"] == scenario]
        observed = {int(row["adaptive_matches"]) for row in rows}
        require(len(observed) == 1, f"Different adaptive match totals in {scenario}")
        require(len({row["permutation_seed"] for row in rows}) == len(rows), f"Duplicate seed in {scenario}")
        observed = observed.pop()
        matches = [int(row["matches"]) for row in rows]
        sd = statistics.stdev(matches)
        scenarios[scenario] = {
            "draws": len(rows),
            "unpermuted_matches": observed,
            "mean_permuted": statistics.mean(matches),
            "range": [min(matches), max(matches)],
            "sample_sd": sd,
            "monte_carlo_mean_se": sd / math.sqrt(len(matches)),
            "less_equal_greater": [
                sum(match < observed for match in matches),
                sum(match == observed for match in matches),
                sum(match > observed for match in matches),
            ],
        }
    return {"verified_hash_mode": hash_mode, "scenarios": scenarios}



def check_manifest(fold, digest, fingerprint, sites, frames, run_digests, reference_run):
    path = PREPARED / "splits" / fingerprint[:20]
    ready = read_json(path / "READY.json")
    require(ready["split_fingerprint"] == fingerprint, f"Wrong split fingerprint for fold {fold}")
    require(ready["manifest_sha256"] == digest, f"Wrong recorded digest for fold {fold}")
    digest_mode = verify_digest(path / "manifest.csv", digest)
    config = read_json(TRAINING / "artifacts" / "experiments" / f"fold{fold}_rf_s42" / "config.json")
    settings = config["split"]
    require(settings["protocol"] == ready["protocol"] == "combined", f"Wrong split protocol in fold {fold}")
    val_sites = set(settings["validation_sites"])
    test_sites = set(settings["test_sites"])
    require(val_sites.isdisjoint(test_sites), f"Overlapping configured validation and test sites in fold {fold}")
    partitions = ["test" if site in test_sites else "validation" if site in val_sites else "train" for _, site in sites]
    boundaries = [(left[0] + right[0]) / 2 for left, right in zip(sites, sites[1:])]
    cross_part = [bound for index, bound in enumerate(boundaries) if partitions[index] != partitions[index + 1]]
    guard = float(settings["spatial_guard_m"])
    envelope = ready["camera_envelope_assumption_m"]
    require(envelope == config["alignment"]["uncertainty_m"] + config["alignment"]["camera_footprint_m"], "Envelope mismatch")
    require(config["alignment"]["mode"] == ready["alignment_mode"] == "nominal", "Unexpected alignment mode")
    require(not ready["alignment_checks"], "Unexpected independent alignment check")

    def permitted(low, high, partition):
        sector = bisect.bisect_left(boundaries, (low + high) / 2)
        return partitions[sector] == partition and not any(low - guard < b < high + guard for b in cross_part)

    rows = read_csv(path / "manifest.csv")
    ids = set()
    by_partition = {
        part: {"runs": set(), "frames": set(), "windows": set(), "positive_sites": set(), "labels": Counter()}
        for part in PARTITIONS
    }
    expected_validation = set(settings["validation_runs"])
    expected_test = set(settings["test_runs"])
    require(expected_validation.isdisjoint(expected_test), f"Configured runs overlap in fold {fold}")
    for row in rows:
        window = row["window_id"]
        require(window not in ids, f"Duplicate window in fold {fold}: {window}")
        ids.add(window)
        run = row["run_id"]
        part = row["partition"]
        expected_part = "test" if run in expected_test else "validation" if run in expected_validation else "train"
        require(part == expected_part == row["spatial_partition"], f"Partition disagreement in fold {fold}: {window}")
        chainage = float(row["chainage_m"])
        sector = bisect.bisect_left(boundaries, chainage)
        require(int(row["sector_site_id"]) == sites[sector][1], f"Wrong sector in fold {fold}: {window}")
        require(permitted(float(row["support_min_m"]), float(row["support_max_m"]), part),
                f"Raw support crosses a partition in fold {fold}: {window}")
        items = by_partition[part]
        items["windows"].add(window)
        items["runs"].add(run)
        label = int(row["label"])
        items["labels"][label] += 1
        if label == 1:
            items["positive_sites"].add(int(row["site_id"]))
        candidates = json.loads(row["candidate_frame_ids"])
        offsets = json.loads(row["candidate_offsets_m"])
        require(len(candidates) == len(offsets) and bool(candidates), f"Missing/mismatched paired candidates in fold {fold}: {window}")
        for frame, offset in zip(candidates, offsets):
            items["frames"].add(frame)
            frame_run, nominal_chainage = frames[frame]
            require(frame_run == run, f"Candidate belongs to another run in fold {fold}: {window}")
            require(math.isclose(nominal_chainage, chainage + offset, abs_tol=1e-7, rel_tol=0.0),
                    f"Candidate position does not reproduce frame inventory in fold {fold}: {window}")
            require(permitted(nominal_chainage - envelope, nominal_chainage + envelope, part),
                    f"Nominal frame envelope crosses a partition in fold {fold}: {window}")
    published = {part["partition"]: part for part in ready["summary"]}
    for part, items in by_partition.items():
        original = published[part]
        labels = items["labels"]
        require(original["rows"] == len(items["windows"]) == original["paired_rows"], f"Partition row counts differ in fold {fold}: {part}")
        require(original["supervised"] == labels[1] + labels[0] and original["positives"] == labels[1], f"Label counts differ in fold {fold}: {part}")
        require(original["runs"] == len(items["runs"]) and set(original["positive_sites"]) == items["positive_sites"],
                f"Run or site counts differ in fold {fold}: {part}")
    for left, right in itertools.combinations(by_partition.values(), 2):
        for key in ("runs", "frames", "windows", "positive_sites"):
            require(left[key].isdisjoint(right[key]), f"{key} overlaps between partitions in fold {fold}")
        require({run_digests[r] for r in left["runs"]}.isdisjoint(run_digests[r] for r in right["runs"]),
                f"Recorded run source digests overlap in fold {fold}")
    require(reference_run in by_partition["train"]["runs"], f"Reference is not a training run in fold {fold}")
    output = {
        "manifest_hash_mode": digest_mode,
        "camera_envelope_m": envelope,
        "spatial_guard_m": guard,
        "sample_embargo": settings["sample_embargo"],
        "partitions": {
            part: {
                "windows": len(items["windows"]),
                "runs": len(items["runs"]),
                "candidate_frame_ids": len(items["frames"]),
                "positive_sites": sorted(items["positive_sites"]),
                "label_counts": dict(items["labels"]),
            }
            for part, items in by_partition.items()
        },
    }
    return output, by_partition


def audit_splits():
    protocol = read_json(EVIDENCE / "spatial_benchmark" / "protocol.json")
    ready = read_json(PREPARED / "READY.json")
    file_modes = {
        name: verify_digest(PREPARED / name, ready["artifacts"][name])
        for name in ("sites.csv", "frames.csv", "runs.csv", "reference.json")
    }
    sites = sorted((float(row["chainage_m"]), int(row["id"])) for row in read_csv(PREPARED / "sites.csv"))
    frames = {
        row["frame_id"]: (row["run_id"], float(row["chainage_m"]))
        for row in read_csv(PREPARED / "frames.csv")
        if not row["rejection_reason"]
    }
    run_digests = {row["run_id"]: row["source_sha256"] for row in read_csv(PREPARED / "runs.csv")}
    reference_run = read_json(PREPARED / "reference.json")["source_run"]
    require(reference_run == ready["preparation_config"]["reference_run"], "Reference run mismatch")
    inputs = protocol["inputs"]
    combinations = {(row["fold"], row["seed"], row["model"]) for row in inputs}
    require(len(inputs) == 27 and len(combinations) == 27, "Expected 27 distinct fold/seed/model input records")
    split_inputs = {
        (run["fold"], run["manifest_sha256"], run["split_fingerprint"]) for run in inputs
    }
    require(len(split_inputs) == 3 and {value[0] for value in split_inputs} == {1, 2, 3}, "Unexpected split fingerprints")
    fold_results = {}
    usage = {}
    for fold, digest, fingerprint in sorted(split_inputs):
        fold_results[fold], usage[fold] = check_manifest(fold, digest, fingerprint, sites, frames, run_digests, reference_run)
        require(fold_results[fold]["partitions"]["test"]["positive_sites"] == protocol["shared_covered_sites"][str(fold)],
                f"Test sites do not match benchmark support for fold {fold}")
    reuse = {}
    for fold, other_fold in itertools.permutations(usage, 2):
        for part in PARTITIONS:
            source = usage[fold]["test"]
            comparison = usage[other_fold][part]
            reuse[f"{fold}/test to {other_fold}/{part}"] = {
                name: len(source[name] & comparison[name]) for name in ("runs", "frames", "windows", "positive_sites")
            }
    return {"verified_inventory_hash_modes": file_modes, "reference_run": reference_run, "folds": fold_results, "cross_fold_reuse": reuse}


def audit_dr_train_lineage():
    reconstructed_path = EVIDENCE / "dr_train_reconstruction.json"
    reconstructed = read_json(reconstructed_path)
    chronology = read_json(EVIDENCE / "dr_train_duplicate_date_bins.json")
    numeric_qc = read_json(EVIDENCE / "dr_train_validate_manifest.json")
    archive = read_json(EVIDENCE / "dr_train_archive_checksum_status.json")
    hash_mode = verify_digest(reconstructed_path, chronology["source_reconstruction_summary_sha256"])
    require(numeric_qc["provenance_manifest_sha256"] == reconstructed["local_artifact_sha256"]["traversal_manifest.jsonl"],
            "Numeric QC does not point to the reconstructed manifest")
    require(sum(row["traversals"] for row in chronology["bins"].values()) == chronology["total_duplicate_traversals"],
            "DR-Train duplicate date bins do not sum to the published total")
    require(sum(row["count"] for row in numeric_qc["outcomes"]) == numeric_qc["tried_count"] == numeric_qc["candidate_count"],
            "DR-Train numeric QC outcomes do not sum to the candidate count")
    require(archive["crosswalk_validated"] == numeric_qc["crosswalk_validated"], "DR-Train crosswalk status is inconsistent")
    return {
        "reconstruction_summary_hash_mode": hash_mode,
        "numeric_qc_references_reconstruction_manifest": True,
        "crosswalk_validated": numeric_qc["crosswalk_validated"],
        "whole_archive_md5_verified": archive["whole_archive_md5_verified"],
    }


if __name__ == "__main__":
    print(json.dumps({
        "spatial": analyze_spatial(),
        "rank_vs_ap": analyze_score_ranking(),
        "permutations": analyze_permutations(),
        "splits": audit_splits(),
        "dr_train": audit_dr_train_lineage(),
    }, indent=2))
