"""Run the 5070 camera study and retain bounded scores on the same predictions."""

from argparse import ArgumentParser
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pandas as pd


def load_study(training):
    sys.path.insert(0, str(training))
    path = training / "scripts" / "run_visual_control_study.py"
    spec = importlib.util.spec_from_file_location("archived_visual_controls", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    return study


def bounded_scorer(source):
    # Keep the frozen evaluation code separate from the training checkout's legacy evaluator.
    package = ModuleType("railvivid_frozen_bounded")
    package.__path__ = [str(source / "railvivid")]
    sys.modules[package.__name__] = package
    from railvivid_frozen_bounded.metrics import select_threshold
    from railvivid_frozen_bounded.events import EVENT_PROTOCOL, EventScorer
    from railvivid_frozen_bounded.replay import OPERATING_RULE

    return EVENT_PROTOCOL, EventScorer, select_threshold, OPERATING_RULE


def capture_rows(study, source, archive):
    protocol, scorer, select_threshold, rule = bounded_scorer(source)
    original = study.eval_row
    cutoffs, traces, rows = {}, [], []

    def evaluate(fold, seed, model_name, evaluation_mode, rf_weight, val_df, val_prob, test_df,
                 test_prob, sites, threshold, threshold_policy, temperature, cohort_fp,
                 split_fp, extra=None):
        row = original(fold, seed, model_name, evaluation_mode, rf_weight, val_df, val_prob,
                       test_df, test_prob, sites, threshold, threshold_policy, temperature,
                       cohort_fp, split_fp, extra)
        metadata = ["window_id", "run_id", "label", "site_id", "chainage_m",
                    "support_min_m", "support_max_m"]
        key = (fold, seed, model_name)
        validation = val_df[metadata].assign(probability=np.clip(val_prob, 1e-12, 1 - 1e-12))
        test = test_df[metadata].assign(probability=np.clip(test_prob, 1e-12, 1 - 1e-12))
        if evaluation_mode == "clean":
            cutoffs[key] = (threshold if threshold_policy == "archived_max_f1"
                            else select_threshold(validation, sites, rule))
            traces.append(validation.assign(fold=fold, seed=seed, model=model_name,
                                            partition="validation", evaluation_mode="clean"))
        selected = cutoffs[key]
        metrics, _ = scorer(test, sites).score(selected)
        traces.append(test.assign(fold=fold, seed=seed, model=model_name,
                                  partition="test", evaluation_mode=evaluation_mode))
        rows.append({
            "fold": fold, "seed": seed, "model": model_name, "evaluation_mode": evaluation_mode,
            "threshold": selected, "test_ap": row["test_ap"], "test_brier": row["test_brier"],
            "test_roc_auc": row["test_roc_auc"], "rf_weight": rf_weight,
            "matches": metrics["true_positive_events"], "false_alerts": metrics["false_positive_events"],
            "recall": metrics["event_recall"], "fa_per_km": metrics["false_alarms_per_km"],
            "flagged_fraction": metrics["flagged_distance_fraction"], "scorer": protocol,
        })
        return row

    study.eval_row = evaluate
    archived = pd.read_csv(archive).sort_values(["fold", "seed", "model", "evaluation_mode"])
    if study.main() != 0 or len(rows) != 90:
        raise RuntimeError("Incomplete matched visual study")
    result = pd.DataFrame(rows).sort_values(["fold", "seed", "model", "evaluation_mode"])
    keys = ["fold", "seed", "model", "evaluation_mode"]
    if not archived[keys].reset_index(drop=True).equals(result[keys].reset_index(drop=True)):
        raise ValueError("The replay did not preserve the archived study matrix")
    scores = ["test_ap", "test_brier", "test_roc_auc"]
    matches_archive = np.allclose(archived[scores], result[scores], rtol=0, atol=1e-7)
    if not matches_archive:
        raise ValueError(f"Archived ranking and calibration metrics differ. Inspect {study.REPORT_DIR}.")
    result.to_csv(study.REPORT_DIR / "bounded_results.csv", index=False)
    pd.concat(traces, ignore_index=True).to_csv(study.REPORT_DIR / "bounded_input_scores.csv.gz",
                                             compression={"method": "gzip", "mtime": 0}, index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    training = args.training_root.resolve()
    study = load_study(training)
    study.DATA_ROOT = training / "artifacts" / "railvivid_v1"
    study.EXPERIMENTS_ROOT = training / "artifacts" / "experiments"
    study.REPORT_DIR = args.output.resolve()
    archive = training / "reports" / "visual_control_study" / "all_study_results.csv"
    capture_rows(study, args.scorer.resolve(), archive)


if __name__ == "__main__":
    main()
