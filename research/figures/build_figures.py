"""Render the two inspection benchmark figures from archived Rail-VIVID tables."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator


OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[1]
EVIDENCE = ROOT / "model_training" / "rail_care" / "evidence" / "spatial_benchmark"
BUDGETS = (1, 2, 3, 5, 10)
PRIMARY_BUDGET = 3
LINE_STYLES = {
    "rf_tcn_local": ("Local RF + TCN", "#173c54", "o", "-", 4),
    "rf_tcn_moving_average": ("10 m moving average", "#994a16", "s", "--", 3),
    "rf_tcn": ("RF + TCN", "#333333", "^", "-.", 2),
    "rf": ("RF", "#636363", "D", (0, (5, 2, 1, 2, 1, 2)), 2),
    "track_ot_full": ("Full TRACK-OT++", "#747474", "x", ":", 1),
}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def rows(filename):
    return read_rows(EVIDENCE / filename)


def at_primary_grid(row):
    return float(row["origin_m"]) == 0.0 and float(row["tolerance_m"]) == 5.0


def configure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.labelcolor": "#171717",
        "axes.edgecolor": "#555555",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.6,
        "xtick.color": "#292929",
        "ytick.color": "#292929",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.45,
        "legend.fontsize": 7.4,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    })


def workload_figure():
    counts = {}
    for row in rows("summary.csv"):
        arm = row["arm"]
        if at_primary_grid(row) and arm in LINE_STYLES:
            budget = int(row["budget"])
            key = arm, budget
            if key in counts or int(row["common_site_opportunities"]) != 81:
                raise ValueError(f"Unexpected workload row: {row}")
            counts[key] = int(row["common_matches"])
    figure, axis = plt.subplots(figsize=(3.5, 2.75), layout="constrained")
    axis.set_axisbelow(True)
    axis.grid(axis="y")
    for arm, (label, color, marker, linestyle, priority) in LINE_STYLES.items():
        axis.plot(
            BUDGETS,
            [counts[arm, budget] for budget in BUDGETS],
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=1.15 if priority > 2 else 0.9,
            marker=marker,
            markersize=4.4,
            markeredgewidth=0.9,
            markerfacecolor=color if arm == "rf_tcn_local" else "white",
            zorder=priority,
        )
    axis.set(
        xlabel="Referral budget per traversal",
        ylabel="Matched site opportunities (of 81)",
        xticks=BUDGETS,
        xlim=(0.65, 10.35),
        ylim=(0, 74),
        yticks=(0, 10, 20, 30, 40, 50, 60, 70),
    )
    axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncols=2,
        columnspacing=0.95,
        handlelength=2.6,
    )
    figure.savefig(OUTPUT / "workload_recovery.png", dpi=600)
    plt.close(figure)


def paired_figure():
    local = "rf_tcn_local"
    comparison = ("rf_tcn", "rf_tcn_moving_average")
    counts = {}
    site_keys = set()
    for row in rows("by_site.csv"):
        if not at_primary_grid(row) or int(row["budget"]) != PRIMARY_BUDGET:
            continue
        arm = row["arm"]
        if arm not in (local, *comparison):
            continue
        site_key = int(row["fold"]), int(row["site_id"])
        key = (arm, *site_key)
        if key in counts or int(row["observations"]) != 9:
            raise ValueError(f"Unexpected site row: {row}")
        counts[key] = int(row["matches"])
        site_keys.add(site_key)
    sites = sorted(site_keys)
    if len(sites) != 9:
        raise ValueError("Expected nine distinct site rows")

    figure, axis = plt.subplots(figsize=(3.5, 3.05), layout="constrained")
    axis.set_axisbelow(True)
    axis.grid(axis="x")
    axis.axvline(0, color="#333333", linewidth=0.8, zorder=1)
    for index in range(len(sites) - 1):
        if sites[index][0] != sites[index + 1][0]:
            axis.axhline(index + 0.5, color="#bbbbbb", linewidth=0.65, zorder=0)

    for arm, offset, marker, color in zip(comparison, (-0.16, 0.16), ("o", "s"), ("#173c54", "#994a16")):
        differences = [counts[(local, *site)] - counts[(arm, *site)] for site in sites]
        positions = [index + offset for index in range(len(sites))]
        axis.hlines(positions, 0, differences, color=color, linewidth=0.7, alpha=0.7, zorder=2)
        axis.plot(
            differences,
            positions,
            linestyle="none",
            marker=marker,
            markersize=4.2,
            markeredgewidth=0.85,
            markeredgecolor=color,
            markerfacecolor=color if arm == "rf_tcn" else "white",
            label=f"vs. {LINE_STYLES[arm][0]}",
            zorder=3,
        )
    axis.set(
        xlabel="Match difference for local RF + TCN",
        yticks=range(len(sites)),
        yticklabels=[f"Site {site}" for _, site in sites],
        ylim=(len(sites) - 0.5, -0.5),
        xlim=(-5.7, 6.7),
    )
    axis.tick_params(axis="y", left=False)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
    axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncols=2,
        columnspacing=1,
        handletextpad=0.3,
    )
    figure.savefig(OUTPUT / "paired_site_effects.png", dpi=600)
    plt.close(figure)



def workflow_figure():
    figure, axis = plt.subplots(figsize=(3.5, 2.85))
    figure.subplots_adjust(left=0.015, right=0.985, top=0.98, bottom=0.025)
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")

    def box(x, y, width, height, label, fill="white"):
        axis.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor="#444444", linewidth=0.75))
        axis.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=7.6, linespacing=1.15)

    def arrow(start, end):
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=6.8, color="#414141",
                                       linewidth=0.7, shrinkA=1, shrinkB=1))

    box(0.035, 0.835, 0.545, 0.14, "Fit and calibrate on\ndevelopment data", "#ededed")
    box(0.035, 0.645, 0.545, 0.14, "Held-out sensor scores\nand common route grid")
    box(0.035, 0.455, 0.545, 0.14, "Select up to K\nspatial referrals")
    box(0.645, 0.455, 0.32, 0.14, "Independent\nsurvey targets")
    box(0.15, 0.245, 0.70, 0.14, "Match eligible targets to referrals\none-to-one within tolerance")
    box(0.08, 0.035, 0.84, 0.14, "Report site recovery, actual referrals\nand route coverage", "#ededed")

    arrow((0.3075, 0.835), (0.3075, 0.785))
    arrow((0.3075, 0.645), (0.3075, 0.595))
    arrow((0.3075, 0.455), (0.3075, 0.385))
    arrow((0.805, 0.455), (0.805, 0.385))
    arrow((0.5, 0.245), (0.5, 0.175))
    figure.savefig(OUTPUT / "inspection_workflow.png", dpi=600)
    plt.close(figure)



def acquisition_figure():
    styles = {
        "rf_tcn_local": LINE_STYLES["rf_tcn_local"],
        "rf_track_ot_equal": ("Equal RF + TRACK-OT++", "#994a16", "s", "--", 3),
        "rf": LINE_STYLES["rf"],
        "track_ot_full": LINE_STYLES["track_ot_full"],
    }
    by_arm = {arm: [] for arm in styles}
    pass_support = {}
    archive = EVIDENCE.parent / "referral_optimization" / "summary.csv"
    for row in read_rows(archive):
        arm = row["model"]
        settings = tuple(float(row[column]) for column in ("segment_m", "origin_m", "separation_m", "tolerance_m"))
        if settings != (5.0, 0.0, 20.0, 10.0) or int(row["budget"]) != PRIMARY_BUDGET:
            continue
        if arm not in styles or row["policy"] != "greedy":
            continue
        passes = int(row["passes"])
        lists = int(row["lists"])
        opportunities = int(row["covered_sites"])
        km = passes * float(row["mean_route_km"])
        expected = pass_support.setdefault(passes, (km, lists, opportunities))
        if expected != (km, lists, opportunities) or opportunities != 3 * lists:
            raise ValueError(f"Unmatched acquisition support: {row}")
        by_arm[arm].append((passes, km, int(row["matches"]) / lists))

    figure, axis = plt.subplots(figsize=(3.5, 3.0), layout="constrained")
    axis.set_axisbelow(True)
    axis.grid(axis="y")
    for arm, (label, color, marker, linestyle, priority) in styles.items():
        series = sorted(by_arm[arm])
        if [item[0] for item in series] != [1, 2, 3]:
            raise ValueError(f"Incomplete acquisition settings for {arm}")
        axis.plot(
            [item[1] for item in series], [item[2] for item in series],
            color=color, marker=marker, linestyle=linestyle, label=label,
            linewidth=1.1, markersize=5 if arm == "rf" else 4.4, markeredgewidth=0.9,
            markerfacecolor=color if arm == "rf_tcn_local" else "white", zorder=priority,
        )
    axis.set(
        xlabel="Proxy acquisition distance per list (km)",
        ylabel="Mean matched sites per list (max 3)",
        ylim=(0, 3), yticks=(0, 1, 2, 3), xlim=(0.31, 1.55),
    )
    tick_labels = []
    coordinates = []
    for passes, (km, lists, _) in sorted(pass_support.items()):
        noun = "pass" if passes == 1 else "passes"
        coordinates.append(km)
        tick_labels.append(f"{km:.3f}\n{passes} {noun}, {lists} lists")
    axis.set_xticks(coordinates, tick_labels)
    axis.tick_params(axis="x", labelsize=7)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, columnspacing=0.8, handlelength=2.4)
    figure.suptitle("3 referrals · 10 m tolerance · 5 m grid", fontsize=8)
    figure.savefig(OUTPUT / "acquisition_tradeoff.png", dpi=600)
    plt.close(figure)


def ap_recovery_figure():
    followup = ROOT / "model_training" / "followup"
    ap = {
        (row["partner"], row["arm"]): float(row["test_ap_mean"])
        for row in read_rows(followup / "rf_complementarity_evidence" / "summary.csv")
    }
    matches = {
        (row["partner"], row["arm"]): float(row["matches_mean"])
        for row in read_rows(followup / "fixed_referral_complementarity_evidence" / "summary.csv")
        if int(row["passes"]) == 1 and float(row["tolerance_m"]) == 5.0
    }
    if ap.keys() != matches.keys() or len(ap) != 25:
        raise ValueError("AP and recovery must describe the same 25 archived arms")
    ap_leader = max(ap, key=ap.__getitem__)
    recovery_leader = max(matches, key=matches.__getitem__)
    if ap_leader != ("track_ot_no_drift", "fusion_50_50") or recovery_leader != ("tcn", "fusion_val_selected"):
        raise ValueError("Update the annotated leader names to match the input tables")

    figure, axis = plt.subplots(figsize=(3.5, 3.0), layout="constrained")
    axis.set_axisbelow(True)
    axis.grid(axis="y")
    ordinary = [key for key in ap if key not in (ap_leader, recovery_leader)]
    axis.scatter([ap[key] for key in ordinary], [matches[key] for key in ordinary],
                 s=13, color="#777777", edgecolors="white", linewidth=0.35, zorder=2)
    leaders = (
        (recovery_leader, "Recovery leader\nValidation-selected RF + TCN", "#173c54", "^", (0.326, 1.48)),
        (ap_leader, "AP leader\nEqual RF + no-drift OT", "#994a16", "s", (0.372, 0.28)),
    )
    for key, label, color, marker, position in leaders:
        point = ap[key], matches[key]
        axis.scatter(*point, s=36, color=color, marker=marker, edgecolors="white", linewidth=0.55, zorder=3)
        axis.annotate(
            label, xy=point, xytext=position, color=color, fontsize=7.2, va="center",
            arrowprops={"arrowstyle": "-", "linewidth": 0.7, "color": color, "shrinkB": 3}, zorder=4,
        )
    axis.set(
        xlabel="Mean guarded window AP",
        ylabel="Mean matched sites per list (max 3)",
        xlim=(0.303, 0.459), xticks=(0.31, 0.35, 0.39, 0.43),
        ylim=(0.1, 1.62), yticks=(0.25, 0.50, 0.75, 1.0, 1.25, 1.50),
    )
    figure.suptitle("1 pass · 3 referrals · 5 m tolerance\n25 arms, 27 lists per arm", fontsize=8)
    figure.savefig(OUTPUT / "ap_vs_site_recovery.png", dpi=600)
    plt.close(figure)


if __name__ == "__main__":
    configure()
    workload_figure()
    paired_figure()
    workflow_figure()
    acquisition_figure()
    ap_recovery_figure()
