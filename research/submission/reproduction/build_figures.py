"""Render publication figures from the independently reproduced Phase V tables."""

from argparse import ArgumentParser
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from verify_evidence import HERE, LOCAL, SMOOTH

BLUE = "#17618a"
ORANGE = "#a63e22"
INK = "#172e43"
GRAY = "#647686"
CAPTIONS = {
    "Fig1": ("Referral evaluation on an illustrative corridor. Window scores are reduced to an eligible chainage grid. "
             "Three score-driven referrals undergo one-to-one matching after selection. Shapes and distances are illustrative."),
    "Fig2": ("Window average precision versus mean recovered sites per list for 25 archived arms. One pass, "
             "three referrals and 5 m tolerance. The AP leader ranks tenth in site recovery. Arms share predictions and sites."),
    "Fig3": ("Greedy and exact additive selection on six frozen score rules at the primary workload. "
             "Counts pool 81 repeated opportunities from nine sites. Error bars would require an independent sampling design."),
    "Fig4": ("Sensitivity to workload and tolerance at 5 m grid spacing and zero origin, and to grid origin at the primary setting. "
             "Counts share physical sites. The design alternatives are descriptive repeated evaluations."),
    "Fig5": ("Broadband and 24–34 mm target-to-flank ratios within each CITEF run and selected interval. "
             "All eight paired changes favor the wavelength band. Flanks have unknown defect status."),
    "Fig6": ("DR-Train canonical cohort eligibility. Numeric quality control retained 6,240 records; "
             "duplicate control retained 6,170 for ranking. GPS-supported and registered counts describe spatial eligibility."),
    "Fig7": ("Known duplicate pairs crossing randomized train/test partitions. Diamonds give means and lines give "
             "empirical 5th to 95th percentiles of 500 draws. The actual chronological boundary crossed zero pairs."),
    "Fig8": ("Evidence scope across the three datasets. Rail-VIVID estimates retrospective site recovery. "
             "CITEF measures selected interval contrast. DR-Train supports archive provenance and label-free ranking."),
}


def load(name):
    with (HERE / f"tables/{name}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def draw_pipeline():
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 3.1), layout="constrained")
    x = np.linspace(0, 100, 250)
    y = sum(scale * np.exp(-((x-c)/w)**2) for c, w, scale in [(20, 7, .8), (42, 5, .4), (65, 7, 1.0)])
    axes[0].plot(x, y, color=BLUE, label="Illustrative window score")
    axes[0].scatter([20, 42, 65], [.8, .4, 1], color=ORANGE, zorder=4, label="Three selected referrals")
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].set_xlim(0, 100)
    axes[0].set_ylabel("Score")
    axes[0].set_xticks([])
    axes[1].scatter([20, 42, 65], [1, 1, 1], color=ORANGE, label="Referral")
    axes[1].scatter([22, 63, 82], [0, 0, 0], facecolors="white", edgecolors=BLUE, marker="s", label="Inventoried target")
    for a, b in [(20, 22), (65, 63)]:
        axes[1].plot([a, b], [1, 0], color=GRAY, linestyle="--")
    axes[1].set(xlim=(0, 100), ylim=(-.35,1.35), yticks=[0,1], yticklabels=["Targets", "Referrals"],
                xlabel="Illustrative chainage (m)")
    axes[1].text(82, .28, "Unrecovered", color=INK, ha="center", size=8)
    axes[1].text(42, .62, "Unmatched", color=INK, ha="center", size=8)
    return fig


def draw_scatter():
    fig, ax = plt.subplots(figsize=(6.9, 3.4), layout="constrained")
    rows = load("ap_recovery_arms")
    groups = [r for r in rows if r["ap_leader"] == "False"]
    x = [float(r["ap"]) for r in groups]
    y = [float(r["matches_per_list"]) for r in groups]
    ax.scatter(x, y, s=32, facecolors="white", edgecolors=BLUE, linewidth=1.15, label="Other archived arms")
    lead, = (r for r in rows if r["ap_leader"] == "True")
    ax.scatter(float(lead["ap"]), float(lead["matches_per_list"]), marker="D", color=ORANGE,
               s=49, label="Highest window AP")
    ax.set(xlabel="Mean window average precision", ylabel="Mean recovered sites per list", xlim=(0, .52), ylim=(0, 1.54))
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=.22)
    return fig


def draw_primary():
    fig, ax = plt.subplots(figsize=(6.9, 3.75), layout="constrained")
    rows = load("primary_workload")
    y = np.arange(len(rows))
    for offset, code, name, color, hatch in [(-.17, "greedy", "Greedy", BLUE, ""), (.17, "exact", "Exact additive", ORANGE, "///")]:
        bars = ax.barh(y + offset, [int(r[code]) for r in rows], .29, label=name, color=color,
                       edgecolor=color, hatch=hatch, alpha=.93)
        ax.bar_label(bars, padding=3, fontsize=8)
    ax.set(xlim=(0, 81), xlabel="Recovered site opportunities (of 81)", yticks=y,
           yticklabels=[r["method"] for r in rows])
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    return fig


def draw_sensitivity():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), layout="constrained")
    workload = load("budget_tolerance")
    for tol, marker in [(5, "o"), (10, "s"), (15, "^")]:
        for method, color, ls in [(LOCAL, BLUE, "-"), (SMOOTH, ORANGE, "--")]:
            rows = sorted((r for r in workload if r["method"] == method and float(r["tolerance_m"]) == tol),
                          key=lambda r: int(r["budget"]))
            axes[0].plot([int(r["budget"]) for r in rows], [int(r["matches"]) for r in rows],
                         color=color, marker=marker, linestyle=ls, lw=1.2,
                         label=("Local" if method == LOCAL else "Moving avg.") + f", {tol} m")
    axes[0].set(title="(a) Workload and tolerance", xlabel="Referrals per list", ylabel="Matches (of 81)",
                xticks=[1,2,3,5,10], ylim=(0, 86))
    axes[0].legend(frameon=False, fontsize=7.2, ncol=2, loc="lower right")
    for row in load("origin_sensitivity"):
        delta = int(row["delta"])
        axes[1].bar(float(row["origin_m"]), delta, width=.34, color=BLUE if delta > 0 else ORANGE,
                    hatch="" if delta > 0 else "//")
    axes[1].axhline(0, color=INK, linewidth=.75)
    axes[1].set(title="(b) Grid origin", xlabel="Origin offset (m)", ylabel="Local minus moving-average matches",
                xticks=[0,1,2,3,4], ylim=(-6, 7))
    return fig


def draw_citef():
    fig, ax = plt.subplots(figsize=(6.9, 3.5), layout="constrained")
    rows = sorted(load("citef_paired"), key=lambda r: (int(r["run"].split("_")[1][:-3]), r["interval"]))
    for i, r in enumerate(rows):
        a, b = float(r["broadband"]), float(r["wavelength"])
        ax.plot([a,b], [i,i], color=GRAY, lw=1)
        ax.scatter(a, i, facecolor="white", edgecolor=BLUE, marker="o", label="Broadband" if not i else None)
        ax.scatter(b, i, color=ORANGE, marker="D", label="24–34 mm" if not i else None)
    ax.axvline(1, color=GRAY, linestyle="--", linewidth=.8)
    ax.set(yticks=range(len(rows)), yticklabels=[r["run"].split("_")[1].replace("kmh"," km/h") + " " + r["interval"] for r in rows],
           xlabel="Target-to-flank ratio", xlim=(0, 5.5))
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    return fig


def draw_cohort():
    fig, ax = plt.subplots(figsize=(6.9, 3.5), layout="constrained")
    data = {r["stage"]: int(r["count"]) for r in load("dr_train_cohort")}
    labels = ["Publisher candidate keys", "Structural eligibility", "Numeric waveform eligibility",
              "Duplicate-controlled label-free", "GPS route-supported", "Waveform-to-track registered"]
    counts = [data[key] for key in ("publisher_candidates", "structural_eligible", "level1_numeric", "label_free",
                                   "full_level2_route_gps_supported", "full_level2_waveform_position_supported")]
    bars = ax.barh(labels, counts, color=[BLUE]*4+[GRAY]*2, height=.57)
    ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=4)
    ax.set(xlim=(0, 7750), xlabel="Canonical traversal records")
    ax.invert_yaxis()
    return fig


def draw_crossings():
    fig, ax = plt.subplots(figsize=(6.9, 3.3), layout="constrained")
    policies = {
        "random_traversal":"Random traversal", "calendar_date":"Archived calendar date",
        "vehicle_date_sequence_pair":"Vehicle/date/sequence", "acquisition_and_decoded_component":"Acquisition + decoded component",
        "exclude_implicated":"Exclude implicated records"}
    data = {r["policy"]: r for r in load("duplicate_split_crossings")}
    for i, policy in enumerate(policies):
        row = data[policy]
        ax.hlines(i, float(row["p05"]), float(row["p95"]), color=BLUE, lw=2)
        ax.scatter(float(row["mean"]), i, color=ORANGE, marker="D", zorder=3)
    ax.set(yticks=range(len(policies)), yticklabels=list(policies.values()), xlim=(-.7, 36),
           xlabel="Known pairs crossing the split")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    return fig


def draw_boundaries():
    fig, ax = plt.subplots(figsize=(7.1, 2.25), layout="constrained")
    ax.set_axis_off()
    for i, (label, measurement, boundary) in enumerate([
        ("Rail-VIVID", "Fixed-workload site recovery", "One retrospective corridor"),
        ("CITEF", "Wavelength response", "Two selected intervals"),
        ("DR-Train", "Archive and ranking audit", "No verified maintenance labels"),
    ]):
        x = .015 + i * .328
        ax.add_patch(FancyBboxPatch((x,.15), .308,.70, boxstyle="round,pad=.005",
                                   facecolor="white", edgecolor=BLUE, transform=ax.transAxes))
        ax.text(x+.154,.66,label,transform=ax.transAxes,ha="center",fontsize=11,fontweight="bold")
        ax.text(x+.154,.48,measurement,transform=ax.transAxes,ha="center",fontsize=8.3)
        ax.text(x+.154,.29,boundary,transform=ax.transAxes,ha="center",fontsize=8,color=INK)
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"figures")
    parser.add_argument("--format", choices=["png","pdf","eps"], nargs="+", default=["png","pdf"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "text.color": INK,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype":42, "ps.fonttype":42})
    for i, fn in enumerate((draw_pipeline, draw_scatter, draw_primary, draw_sensitivity, draw_citef,
                             draw_cohort, draw_crossings, draw_boundaries), 1):
        fig = fn()
        for extension in args.format:
            fig.savefig(args.output / f"Fig{i}.{extension}", dpi=600, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
