"""Render paper-size plots from the public, aggregate V2 replay tables."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd


LABELS = {
    "archive_blend_local_then_smooth": "Local, then smoothed RF + TCN",
    "archive_blend_local_mean": "Local RF + TCN",
    "archive_blend_moving_average": "Smoothed RF + TCN",
    "archive_blend": "RF + TCN",
    "archive_rf": "Random forest",
    "archive_rail_care": "RAIL-CARE",
    "archive_full": "TRACK-OT++",
}
COLORS = ("#213D5C", "#087E83", "#A55928", "#686D73")


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", bbox_inches="tight", dpi=320)
    svg = output / f"{name}.svg"
    fig.savefig(svg, bbox_inches="tight", metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def plot(results, output):
    summary = pd.read_csv(results / "summary.csv")
    manifest = json.loads((results / "heldout.json").read_text(encoding="utf-8"))
    challenger = manifest["challenger"]
    names = dict(LABELS)
    names[challenger] = "V2 validation challenger"
    same_grid = summary.loc[summary.grid_m.eq(5) & summary.origin_m.eq(0)
                            & summary.passes.eq(1) & summary.tolerance_m.eq(5)]
    primary = same_grid.loc[same_grid.budget.eq(3)].pivot(index="arm", columns="selector", values="hits")
    primary = primary.loc[list(names)]
    fig, ax = plt.subplots(figsize=(7.0, 3.6), layout="constrained")
    y = np.arange(len(primary))
    ax.barh(y - 0.16, primary.greedy, 0.3, color=COLORS[0], label="Greedy")
    ax.barh(y + 0.16, primary.exact, 0.3, color=COLORS[1], label="Exact additive")
    ax.set_yticks(y, [names[arm] for arm in primary.index])
    ax.invert_yaxis()
    ax.set_xlim(0, max(50, primary.max().max()) + 4)
    ax.set_xlabel("Site hits out of 81 repeated opportunities")
    ax.grid(axis="x", color="#E3E6E9", linewidth=0.6)
    ax.set_axisbelow(True)
    for bars in ax.containers:
        ax.bar_label(bars, fontsize=8, padding=3)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, fontsize=8)
    save(fig, output, "primary_site_recovery")

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), sharey=True, layout="constrained")
    for axis, selector in zip(axes, ("greedy", "exact"), strict=True):
        compared = ("archive_blend_local_mean", "archive_blend_moving_average", challenger,
                    "archive_blend_local_then_smooth")
        for i, arm in enumerate(compared):
            rows = same_grid.loc[same_grid.selector.eq(selector) & same_grid.arm.eq(arm)].sort_values("budget")
            axis.plot(rows.budget, rows.hits, marker=("o", "s", "^", "D")[i], color=COLORS[i],
                      label=names[arm], linewidth=1.4, linestyle=("-", "--", "-.", ":")[i])
        axis.set_title("Greedy" if selector == "greedy" else "Exact additive")
        axis.set_xticks([1, 2, 3, 5, 10])
        axis.set_xlabel("Referrals per traversal")
        axis.grid(color="#E3E6E9", linewidth=0.6)
    axes[0].set_ylabel("Site hits out of 81")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, output, "workload_sensitivity")

    pairs = pd.read_csv(results / "paired_primary.csv")
    pairs = pairs.loc[pairs.arm.eq(challenger) & pairs.reference.eq("archive_blend_local_mean")
                      & pairs.selector.eq("greedy")].sort_values("site_id")
    fig, ax = plt.subplots(figsize=(6.4, 2.7), layout="constrained")
    ticks = np.arange(len(pairs))
    ax.bar(ticks, pairs.method_only, color=COLORS[1], label="Challenger only")
    ax.bar(ticks, -pairs.reference_only, color=COLORS[2], label="Local RF + TCN only")
    ax.axhline(0, color="#151515", linewidth=0.6)
    ax.set_xticks(ticks, [str(site) for site in pairs.site_id])
    ax.set_xlabel("Documented site ID")
    ax.set_ylabel("Unshared hits")
    ax.legend(frameon=False, fontsize=8)
    save(fig, output, "paired_site_gains_losses")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "svg.fonttype": "none", "svg.hashsalt": "rail-vivid-v2"})
    plot(args.results, args.output)
