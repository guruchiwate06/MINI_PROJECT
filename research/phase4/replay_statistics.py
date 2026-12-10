"""Reproduce Phase IV tables and figures using public aggregates only."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import re

from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = ROOT / "model_training/rail_care/evidence"
FOLLOWUP = ROOT / "model_training/followup"
PHASE4 = HERE / "evidence"


def rows(path):
    return list(csv.DictReader(path.open(encoding="utf-8", newline="")))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def output_csv(records):
    handle = StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return handle.getvalue()


def compute():
    per_site = EVIDENCE / "spatial_benchmark/by_site.csv"
    sensitivity = EVIDENCE / "referral_optimization/summary.csv"
    average_precision = FOLLOWUP / "rf_complementarity_evidence/summary.csv"
    recovery = FOLLOWUP / "fixed_referral_complementarity_evidence/summary.csv"
    local, moving = "rf_tcn_local", "rf_tcn_moving_average"
    site_rows = [r for r in rows(per_site) if (r["origin_m"], r["budget"], r["tolerance_m"]) == ("0.0", "3", "5.0")]
    site_data = defaultdict(dict)
    for r in site_rows:
        site_data[(int(r["fold"]), int(r["site_id"]), int(r["observations"]))][r["arm"]] = int(r["matches"])
    site_table = [dict(fold=fold, site=site, opportunities=n, local=counts[local], moving=counts[moving],
                       delta=counts[local]-counts[moving]) for (fold, site, n), counts in sorted(site_data.items())]

    arms = {local, moving, "rf_tcn", "track_ot_full", "rail_care"}
    policy_rows = [r for r in rows(sensitivity) if r["passes"] == "1" and r["model"] in arms]
    policy_table = [{k: r[k] for k in ("segment_m", "origin_m", "separation_m", "budget", "tolerance_m",
                                     "model", "policy", "matches", "covered_sites", "referrals")}
                    for r in policy_rows if r["policy"] in {"greedy", "exact_additive"}]

    aps = {(r["partner"], r["arm"]): float(r["test_ap_mean"]) for r in rows(average_precision)}
    groups = defaultdict(dict)
    for r in rows(recovery):
        groups[int(r["passes"]), float(r["tolerance_m"])][r["partner"], r["arm"]] = (
            float(r["matches_mean"]), float(r["segment_ap_mean"]))
    ap_table = []
    for (passes, tolerance), group in sorted(groups.items()):
        if set(group) != set(aps):
            raise ValueError("The archived AP/recovery join changed")
        keys = sorted(group)
        ap, hits, segment = zip(*[(aps[key], *group[key]) for key in keys])
        ranks = rankdata([-v for v in hits])
        best = max(range(len(ap)), key=ap.__getitem__)
        ap_table.append(dict(passes=passes, tolerance_m=tolerance, arms=len(keys),
                             window_ap_spearman=f"{spearmanr(ap, hits).statistic:.6f}",
                             segment_ap_spearman=f"{spearmanr(segment, hits).statistic:.6f}",
                             ap_leader_recovery_rank=float(ranks[best])))

    total = sum(r["delta"] for r in site_table)
    origins = defaultdict(dict)
    for row in policy_table:
        if (row["segment_m"], row["separation_m"], row["budget"], row["tolerance_m"], row["policy"]) == (
                "5.0", "20.0", "3", "5.0", "greedy") and row["model"] in {local, moving}:
            origins[row["origin_m"]][row["model"]] = int(row["matches"])
    deltas = [group[local] - group[moving] for group in origins.values()]
    facts = {
        "source_sha256_lf": {path.relative_to(ROOT).as_posix(): digest(path)
                             for path in (per_site, sensitivity, average_precision, recovery,
                                          *sorted(PHASE4.glob("duplicate*.json")))},
        "physical_sites": len(site_table),
        "physical_corridors": 1,
        "opportunities": sum(r["opportunities"] for r in site_table),
        "local_matches": sum(r["local"] for r in site_table),
        "moving_average_matches": sum(r["moving"] for r in site_table),
        "drop_site_per_difference": {row["site"]: total - row["delta"] for row in site_table},
        "drop_fold_difference": {fold: total - sum(r["delta"] for r in site_table if r["fold"] == fold)
                                 for fold in range(1, 4)},
        "origin_positive_negative_tied": [sum(v > 0 for v in deltas), sum(v < 0 for v in deltas), deltas.count(0)],
        "illustrative_exchangeable_cluster_n_eff": {str(rho): round(81/(1+8*rho), 2) for rho in (0, .1, .3, .5, 1)},
    }
    return {"paired_sites.csv": output_csv(site_table), "policy_sensitivity.csv": output_csv(policy_table),
            "ap_recovery.csv": output_csv(ap_table), "statistical_replay.json": json.dumps(facts, indent=2, sort_keys=True) + "\n"}


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 220, "axes.titleweight": "bold"})
    styles = {"color": "#13596a", "lw": 2.6}
    outcomes = load(PHASE4 / "duplicate_leakage.json")["partition_crossing"]
    labels = ["Random traversal", "Published calendar date", "Vehicle/date/sequence",
              "Acquisition + duplicate component", "Exclude 70 implicated records"]
    keys = ["random_traversal", "calendar_date", "vehicle_date_sequence_pair",
            "acquisition_and_decoded_component", "exclude_implicated"]
    figure, axis = plt.subplots(figsize=(8.1, 3.5), layout="constrained")
    for index, key in enumerate(keys):
        current = outcomes[key]
        low, _, high = current["cross_partition_pairs_p05_p50_p95"]
        axis.hlines(index, low, high, **styles)
        axis.scatter(current["cross_partition_pairs_mean"], index, color="#be522c", marker="D", zorder=3)
    axis.set(yticks=list(range(len(keys))), yticklabels=labels, xlim=(-1, 36),
             xlabel="Known duplicate pairs crossing train/test", title="Grouping changes duplicate exposure")
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=.18)
    axis.text(1, -0.32, "Diamond = mean. Line = 5th–95th percentile of 500 draws per split policy.",
              transform=axis.transAxes, ha="right", fontsize=9, color="#334155")
    figure.savefig(HERE / "figures/duplicate_crossings.png", bbox_inches="tight")
    plt.close(figure)

    cohort = (HERE.parent / "phase3/COHORT_CONSTRUCTION.md").read_text(encoding="utf-8")
    counts = [int(r.replace(",", "")) for r in re.findall(
        r"(?:Publisher candidate keys|Structurally eligible|Level 1 numeric waveform\*\*|Common label-free feature support\*\*) \| (?:\*\*)?([\d,]+)", cohort)]
    if len(counts) != 4:
        raise ValueError("Phase III cohort table changed")
    stages = ["Publisher candidate keys", "Structural eligibility", "Numeric waveform eligibility",
              "Duplicate-controlled label-free cohort"]
    figure, axis = plt.subplots(figsize=(8.1, 3.5), layout="constrained")
    axis.barh(stages, counts, color=["#60778a", "#60778a", "#13596a", "#13596a"], height=.55)
    for i, count in enumerate(counts):
        axis.text(count + 85, i, f"{count:,}", va="center", fontweight="bold")
    axis.invert_yaxis()
    axis.set(xlim=(0, 7550), xlabel="Canonical traversal records", title="Four cohort stages in the DR-Train audit")
    axis.grid(axis="x", alpha=.17)
    figure.savefig(HERE / "figures/dr_train_cohort.png", bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    destination = HERE / "generated"
    destination.mkdir(exist_ok=True)
    for name, content in compute().items():
        target = destination / name
        if args.check:
            if target.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Published table differs: {name}")
        else:
            target.write_text(content, encoding="utf-8", newline="\n")
    if args.figures:
        (HERE / "figures").mkdir(exist_ok=True)
        figures()
