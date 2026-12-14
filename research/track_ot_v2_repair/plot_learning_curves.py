"""Plot factorial learning curves and train/validation gaps from aggregate metrics."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd


CURVES = {
    "compact_bce": ("Compact BCE", "#596F80", "--"),
    "compact_weighted": ("Compact weighted", "#087E83", "-"),
    "historical_bce": ("Residual BCE", "#9A591B", "--"),
    "historical_weighted": ("Residual weighted", "#624485", "-"),
}


def render(aggregate, output):
    table = pd.read_csv(aggregate)
    fits = table.loc[table.fit.isin(CURVES)]
    fig, panels = plt.subplots(1, 2, figsize=(7.0, 3.0), layout="constrained")
    for axis, partition in zip(panels, ("train", "validation"), strict=True):
        metric = f"{partition}_auc"
        for fit, (label, paint, pattern) in CURVES.items():
            summary = fits.loc[fits.fit.eq(fit)].groupby("epoch")[metric].agg(["mean", "count"])
            summary = summary.loc[summary["count"].eq(9)]
            axis.plot(summary.index, summary["mean"], color=paint, linestyle=pattern, label=label)
        axis.axhline(.5, color="#86919A", lw=.7, alpha=.8)
        axis.set(xlabel="Epoch", title=partition.capitalize(), ylim=(.35, 1.02))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#E1E5E8", linewidth=.65)
    panels[0].set_ylabel("Mean window ROC AUC")
    handles, labels = panels[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.aggregate, args.output)
