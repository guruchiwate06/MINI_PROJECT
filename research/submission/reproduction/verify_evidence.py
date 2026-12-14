"""Freeze and independently reconcile the public inputs for the Phase V paper."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import subprocess

from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
START = "5ae6e45346c4b93ed34f8560e25f1c6d367dade0"
E = "model_training/rail_care/evidence/"
F = "model_training/followup/"
P3 = "research/phase3/"
P4 = "research/phase4/"
SPATIAL = E + "spatial_benchmark/"
OPT = E + "referral_optimization/"
CITEF = E + "phase2_citef_wavelength_full/"
PHYS = E + "physics_baselines/"
AP = F + "rf_complementarity_evidence/summary.csv"
REC = F + "fixed_referral_complementarity_evidence/summary.csv"
BROADBAND = E + "citef_interval_pilot/contrasts.csv"
LOCAL = "rf_tcn_local"
SMOOTH = "rf_tcn_moving_average"
MODELS = {"rf": "Random forest", "rf_tcn": "RF + TCN", LOCAL: "Local RF + TCN",
          SMOOTH: "Moving-average RF + TCN", "rail_care": "RAIL-CARE", "track_ot_full": "Full TRACK-OT++"}
INPUTS = (
    SPATIAL + "summary.csv", SPATIAL + "by_site.csv", SPATIAL + "protocol.json", SPATIAL + "speed_direction.csv",
    OPT + "summary.csv", OPT + "protocol.json", OPT + "paired_policy_summary.json",
    AP, REC, F + "fixed_referral_complementarity_evidence/protocol.json",
    PHYS + "summary.csv", PHYS + "protocol.json", BROADBAND, CITEF + "spatial_contrasts.csv",
    CITEF + "protocol.json", P3 + "generated/eligibility.csv", P3 + "evidence/waveform_full.json",
    P3 + "evidence/label_free.json", P3 + "evidence/duplicate_audit.json",
    P3 + "evidence/schedule_register.json", P3 + "evidence/beechview_coverage.json",
    P4 + "evidence/duplicate_verify.json", P4 + "evidence/duplicate_leakage.json",
    P4 + "evidence/duplicate_recorded_dates.json", P4 + "generated/statistical_replay.json",
    E + "dr_train_phase2_archive/numeric_qc_summary.json", E + "clean_block_permutations/protocol.json",
    "research/phase2/PREDICTION_ARTIFACT_REGISTRY.csv", "research/phase2/PREDICTION_ARTIFACT_RECOVERY.md",
    "research/LEAKAGE_AUDIT.md", "research/DATASET_PROVENANCE_REPORT.md",
    "research/RESEARCH_STATE.md", "research/REPOSITORY_AUDIT.md", "research/STATISTICAL_ANALYSIS.md",
    "research/phase2/CAMERA_SHORTCUT_AUDIT.md", P3 + "LABEL_FREE_BENCHMARK.md",
    P4 + "SENSOR_TIMEBASE_AUDIT.md", P4 + "MAINTENANCE_SOURCE_DISCOVERY.md",
    "model_training/track_ot/model.py",
    "model_training/rail_care/referral_selection.py", "model_training/rail_care/run_spatial_benchmark.py",
    "model_training/rail_care/run_referral_optimization.py", P4 + "replay_statistics.py",
)


def require(condition, description):
    if not condition:
        raise ValueError(description)


def csv_rows(relative):
    with (ROOT / relative).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def json_item(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def csv_text(records):
    with StringIO(newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        return handle.getvalue()


def frozen_manifest():
    files = []
    for relative in INPUTS:
        raw = subprocess.check_output(["git", "show", f"{START}:{relative}"], cwd=ROOT)
        source = subprocess.check_output(
            ["git", "log", "-1", "--format=%H", START, "--", relative], cwd=ROOT, text=True).strip()
        content = (ROOT / relative).read_bytes().replace(b"\r\n", b"\n")
        require(content == raw.replace(b"\r\n", b"\n"), f"Pinned source differs: {relative}")
        files.append({"path": relative, "source_commit": source, "sha256_lf": sha256(content).hexdigest()})
    return {
        "source_commit": START, "source_branch": "research/rail-bench-phase4",
        "source_ci": "https://github.com/guruchiwate06/MINI_PROJECT/actions/runs/48545577097",
        "raw_data_access": "Private dependencies of historical replays stay with providers and the RTX 5070.",
        "primary": dict(passes=1, budget=3, tolerance_m=5, grid_m=5, origin_m=0,
                        min_separation_strict_m=20, site_opportunities=81, distinct_sites=9, corridors=1),
        "duplicate_rerandomization": dict(draws=500, seed=9143, approximate_test_fraction=.2),
        "replay_commands": [
            "python research/submission/reproduction/verify_evidence.py --check",
            "python model_training/rail_care/check_benchmark_release.py",
            "python model_training/rail_care/audit_published_evidence.py",
            "python research/phase2/summarize_evidence.py",
            "python research/phase3/summarize_phase3.py --require-full --output <scratch>",
            "python research/phase4/replay_statistics.py --check",
        ],
        "files": files,
    }


def build():
    spatial = csv_rows(SPATIAL + "summary.csv")
    per_site = csv_rows(SPATIAL + "by_site.csv")
    rules = csv_rows(OPT + "summary.csv")
    opening = ("0.0", "3", "5.0")
    primary = []
    primary_support = {}
    for method, label in MODELS.items():
        row, = [r for r in spatial if r["arm"] == method and
                tuple(r[k] for k in ("origin_m", "budget", "tolerance_m")) == opening]
        exact, = [r for r in rules if r["model"] == method and
                  tuple(r[k] for k in ("passes", "budget", "tolerance_m", "origin_m", "segment_m", "separation_m", "policy"))
                  == ("1", "3", "5.0", "0.0", "5.0", "20.0", "exact_additive")]
        rows = [r for r in per_site if r["arm"] == method and
                tuple(r[k] for k in ("origin_m", "budget", "tolerance_m")) == opening]
        primary_support[method] = {int(r["site_id"]): int(r["observations"]) for r in rows}
        require(sum(int(r["matches"]) for r in rows) == int(row["common_matches"]), f"Site sum: {method}")
        require(row["lists"] == "27" and row["referrals"] == "81" and row["common_site_opportunities"] == "81"
                and exact["covered_sites"] == "81" and exact["referrals"] == "81", f"Primary denominators: {method}")
        primary.append(dict(code=method, method=label, greedy=int(row["common_matches"]),
                            exact=int(exact["matches"]), opportunities=81))
    require([r["greedy"] for r in primary] == [28, 36, 42, 41, 28, 10], "Primary findings")
    require([r["exact"] for r in primary] == [28, 36, 42, 42, 29, 14], "Exact findings")
    support = primary_support[LOCAL]
    require(len(support) == 9 and all(v == 9 for v in support.values())
            and all(s == support for s in primary_support.values()), "Matched sites")

    origins = defaultdict(dict)
    workload = []
    for row in spatial:
        origin, k, tolerance = (float(row["origin_m"]), int(row["budget"]), float(row["tolerance_m"]))
        if row["arm"] in (LOCAL, SMOOTH):
            hits = int(row["common_matches"])
            if (k, tolerance) == (3, 5):
                origins[origin][row["arm"]] = hits
            if origin == 0:
                workload.append(dict(method=row["arm"], budget=k, tolerance_m=tolerance, matches=hits,
                                     denominator=int(row["common_site_opportunities"])))
    origin_rows = [dict(origin_m=o, local=r[LOCAL], moving_average=r[SMOOTH], delta=r[LOCAL] - r[SMOOTH])
                   for o, r in sorted(origins.items())]
    require((sum(r["delta"] > 0 for r in origin_rows), sum(r["delta"] < 0 for r in origin_rows)) == (5, 5),
            "Grid origin ordering")
    site_rows = []
    for s in sorted(support):
        match = {r["arm"]: r for r in per_site if int(r["site_id"]) == s and r["arm"] in (LOCAL, SMOOTH)
                 and tuple(r[k] for k in ("origin_m", "budget", "tolerance_m")) == opening}
        a, b = match[LOCAL], match[SMOOTH]
        d = int(a["matches"]) - int(b["matches"])
        site_rows.append(dict(site=s, fold=int(a["fold"]), local=int(a["matches"]), moving_average=int(b["matches"]),
                              delta=d, delete_site_delta=1-d))
    require([min(r["delete_site_delta"] for r in site_rows), max(r["delete_site_delta"] for r in site_rows)] == [-5, 6],
            "Leave-one-site sensitivity")

    aps = {(r["partner"], r["arm"]): float(r["test_ap_mean"]) for r in csv_rows(AP)}
    joined = defaultdict(dict)
    for row in csv_rows(REC):
        key = (row["partner"], row["arm"])
        joined[int(row["passes"]), float(row["tolerance_m"])][key] = float(row["matches_mean"])
    ranking, scatter = [], []
    ap_leader = max(aps, key=aps.get)
    for (passes, tolerance), group in sorted(joined.items()):
        require(set(aps) == set(group) and len(group) == 25, "Matched 25-arm join")
        keys = sorted(group)
        ranks = dict(zip(keys, rankdata([-group[key] for key in keys])))
        ranking.append(dict(passes=passes, tolerance_m=tolerance, arms=len(keys),
                            rho=round(float(spearmanr([aps[k] for k in keys], [group[k] for k in keys]).statistic), 6),
                            window_ap_leader_site_rank=float(ranks[ap_leader]),
                            window_ap_leader_recovered=round(group[ap_leader], 6),
                            highest_site_recovery=round(max(group.values()), 6)))
        if (passes, tolerance) == (1, 5):
            scatter = [dict(partner=k[0], arm=k[1], ap=aps[k], matches_per_list=group[k],
                            site_rank=float(ranks[k]), ap_leader=k == ap_leader) for k in keys]
    require(ranking[0]["window_ap_leader_site_rank"] == 10.0 and ranking[0]["rho"] == 0.694380, "Primary AP result")
    rank_outside_top_tie = sum(r["window_ap_leader_recovered"] < r["highest_site_recovery"] for r in ranking)
    require(rank_outside_top_tie == 3, "AP leader out of top set in three configurations")

    physical = [r for r in csv_rows(PHYS + "summary.csv")
                if (r["passes"], r["budget"], r["tolerance_m"]) == ("1", "3", "5.0")
                and r["arm"] in {"axle_rms", "logistic_66_features", "archived_rf_seed42"}]
    require(len(physical) == 3 and all((r["matches"], r["covered_sites"]) == ("9", "27") for r in physical),
            "Seed-matched physical baselines")

    broadband = {(r["run"], r["interval"]): float(r["target_to_flank_ratio"]) for r in csv_rows(BROADBAND)}
    bands = {(r["run"], r["interval"]): float(r["target_to_flank_ratio"]) for r in csv_rows(CITEF + "spatial_contrasts.csv")
             if r["band"] == "corrugation_24_34_mm" and r["status"] == "verified"}
    require(set(bands) == set(broadband) and len(bands) == 8, "Paired CITEF cells")
    citef = [dict(run=k[0], interval=k[1], broadband=broadband[k], wavelength=bands[k],
                  ratio_difference=bands[k]-broadband[k]) for k in sorted(bands)]
    require(all(r["ratio_difference"] > 0 for r in citef), "CITEF direction")

    cohort = {r["measurement"]: int(r["count"]) for r in csv_rows(P3 + "generated/eligibility.csv")}
    full = json_item(P3 + "evidence/waveform_full.json")
    label_free = json_item(P3 + "evidence/label_free.json")
    duplicate = json_item(P4 + "evidence/duplicate_verify.json")
    split = json_item(P4 + "evidence/duplicate_leakage.json")
    counts = duplicate["counts"]
    require([cohort[k] for k in ("publisher_candidates", "structural_exclusions", "numeric_review",
                               "level1_numeric", "full_feature_waveforms", "full_level2_route_gps_supported",
                               "full_level2_waveform_position_supported", "maintenance_eligible")]
            == [6873, 555, 78, 6240, 35019, 2828, 0, 0], "DR-Train cohort")
    require(dict(full["accepted_by_vehicle"]) == {"LRV4306": 4967, "LRV4313": 1273}
            and 4967 * 5 + 1273 * 8 == cohort["full_feature_waveforms"], "Independent waveform count")
    require([counts[k] for k in ("verified_all_channel_pairs", "verified_pairs_different_dates",
                                "same_decoded_array", "distinct_mat_sha256", "distinct_gps_sha256",
                                "distinct_decoded_gps")] == [35, 34, 175, 175, 35, 0], "Duplicate readback")
    require(label_free["common_feature_traversals"] == 6240 - 2*counts["verified_all_channel_pairs"] == 6170,
            "Label-free cohort")
    crossing = split["partition_crossing"]
    chronological = split["chronological_sensitivity"]["pairs_crossing_uncontrolled_chronological_boundary"]
    require(crossing["calendar_date"]["cross_partition_pairs_mean"] == 11.22 and chronological == 0,
            "Randomized and actual split")
    remote = json_item("research/submission/evidence/RTX_ARCHIVED_PREDICTION_REPLAY.json")
    require(remote["exit_code"] == 0 and remote["source_commit"] == START, "RTX replay identity")
    for check in remote["checks"]:
        raw = (ROOT / (SPATIAL + check["path"])).read_bytes()
        require(any(sha256(data).hexdigest() == check["sha256"] for data in (raw, raw.replace(b"\r\n", b"\n")))
                and len(csv_rows(SPATIAL + check["path"])) == check["rows"], "RTX replay hash and count")
    dr = [dict(stage=key, count=value) for key, value in cohort.items() if key in (
        "publisher_candidates", "level1_numeric", "full_level2_route_gps_supported",
        "full_level2_waveform_position_supported", "maintenance_eligible")]
    dr.insert(1, dict(stage="structural_eligible", count=6873-555))
    dr.append(dict(stage="label_free", count=label_free["common_feature_traversals"]))
    cross_rows = [dict(policy=policy, mean=info["cross_partition_pairs_mean"],
                       p05=info["cross_partition_pairs_p05_p50_p95"][0],
                       p95=info["cross_partition_pairs_p05_p50_p95"][2])
                  for policy, info in crossing.items()]
    return {name: csv_text(records) for name, records in {
        "primary_workload": primary, "origin_sensitivity": origin_rows, "budget_tolerance": workload,
        "paired_site_influence": site_rows, "ap_recovery_sensitivity": ranking, "ap_recovery_arms": scatter,
        "physical_baselines": physical, "citef_paired": citef, "dr_train_cohort": dr,
        "duplicate_split_crossings": cross_rows}.items()}


def write_or_verify(path, content, check):
    if check:
        require(path.read_text(encoding="utf-8") == content, f"Generated evidence differs: {path.name}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    manifest = json.dumps(frozen_manifest(), sort_keys=True, indent=2) + "\n"
    tables = build()
    write_or_verify(HERE / "evidence/FINAL_EVIDENCE_MANIFEST.json", manifest, args.check)
    for name, content in tables.items():
        write_or_verify(HERE / f"tables/{name}.csv", content, args.check)
    print(f"Verified {len(INPUTS)} pinned source files and {len(tables)} manuscript tables")


if __name__ == "__main__":
    main()
