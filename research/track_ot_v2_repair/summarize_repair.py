"""Rebuild the report comparisons from published aggregate evidence."""

from argparse import ArgumentParser
import json
from pathlib import Path

import pandas as pd


def analyze(root):
    dev = root / "development"
    freeze = json.loads((dev / "repair_freeze.json").read_text(encoding="utf-8"))
    choice = freeze["choice"]
    print("Frozen candidate", choice)
    audit = pd.read_csv(dev / "alignment_audit.csv")
    print("\nCohorts")
    print(audit.query("seed==42").drop(columns=["seed", "manifest_sha256"]).to_string(index=False))
    metrics = pd.read_csv(dev / "learning_curves.csv")
    endpoint = ["train_ap", "validation_ap", "train_auc", "validation_auc", "validation_logit_std",
                "validation_positive_mean", "validation_negative_mean", "median_step_norm"]
    means = metrics.loc[metrics.epoch.eq(8)].groupby("fit")[endpoint].mean()
    print("\nLearning at 8 epochs")
    print(means.round(4).to_string())
    factorial = metrics.loc[metrics.epoch.eq(8)].pivot(index=["fold", "seed"], columns="fit",
                                                       values=["validation_ap", "validation_auc"])
    for metric in ("validation_ap", "validation_auc"):
        m = factorial[metric]
        weighting_compact = m.compact_weighted - m.compact_bce
        weighting_residual = m.historical_weighted - m.historical_bce
        print(f"\nFactorial effects for {metric}")
        effects = pd.DataFrame(dict(weighting=(weighting_compact + weighting_residual) / 2,
                                    encoder=(m.historical_weighted - m.compact_weighted
                                             + m.historical_bce - m.compact_bce) / 2,
                                    interaction=weighting_residual - weighting_compact))
        print(effects.groupby("fold").mean().round(4).to_string())
        print("Pooled", effects.mean().round(4).to_dict())
    convergence = metrics.loc[metrics.fit.isin(("compact_weighted", "historical_weighted"))
                              & metrics.epoch.isin((8, 16, 32))]
    print("\nConvergence")
    for name, sub in (("all seeds", convergence), ("seed 42", convergence.query("seed==42"))):
        print(name)
        print(sub.groupby(["fit", "epoch"]).agg(fits=("seed", "size"), train_auc=("train_auc", "mean"),
                    ap=("validation_ap", "mean"), auc=("validation_auc", "mean")).round(4).to_string())
    shortlist = [choice["arm"], f"{choice['rf']}_{choice['spatial']}", "archive_local_then_smooth",
                 "archive_blend_local_mean", "original_v2", "rf18_mean", "rf66_mean", "rf84_mean"]
    for phase in ("development", "heldout"):
        if not (root / phase).exists():
            continue
        summary = pd.read_csv(root / phase / "summary.csv")
        print(f"\n{phase} primary")
        print(summary.query("arm in @shortlist and grid_m==5 and origin_m==0 and passes==1 and budget==3 and tolerance_m==5")[
            ["arm", "selector", "hits", "opportunities", "referrals", "mae_m"]].round(3).to_string(index=False))
        pairs = pd.read_csv(root / phase / "paired_primary.csv")
        print(pairs.groupby(["arm", "selector"])[["both", "method_only", "reference_only", "neither"]]
              .sum().to_string())
    if (root / "fusion").exists():
        print("\nFusion development, chosen spatial treatment")
        treatment = choice["spatial"]
        routing = pd.read_csv(root / "fusion" / "summary.csv")
        chosen = ["rf_only", "equal", "oof_weight", "stack", "residual", "agreement_gate"]
        print(routing.loc[routing.arm.isin([f"{name}_{treatment}" for name in chosen])].to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    analyze(parser.parse_args().evidence)
