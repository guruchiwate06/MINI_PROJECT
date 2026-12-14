"""Verify all archived TRACK-OT++ stresses and rescore at frozen operating points."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd


STRESSES = ("missing_vibration", "missing_vision", "shift_minus15", "shift_minus10",
            "shift_minus5", "shift_plus5", "shift_plus10", "shift_plus15")


def run(source, artifacts, output):
    sys.path.insert(0, str(source.resolve()))
    from railvivid.common import file_hash, read_json, write_csv, write_json
    from railvivid.events import EVENT_PROTOCOL, EventScorer
    from railvivid.metrics import classification_metrics, select_threshold
    from railvivid.replay import (COHORT_COLUMNS, FOLDS, SEEDS, OPERATING_RULE, assert_same_observations,
                                  read_predictions, verify_text_artifact)

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    prepared = artifacts / "railvivid_v1"
    sites_path = prepared / "sites.csv"
    verify_text_artifact(sites_path, read_json(prepared / "READY.json")["artifacts"]["sites.csv"])
    sites = pd.read_csv(sites_path, float_precision="round_trip")
    rows, inputs = [], []
    for fold, seed in product(FOLDS, SEEDS):
        folder = artifacts / "track_ot_multifold" / f"track_ot_pp_fold{fold}_full_s{seed}"
        val_path = folder / "validation_predictions.csv"
        validation = read_predictions(val_path, "validation")
        selected = select_threshold(validation, sites, OPERATING_RULE)
        baseline = None
        for condition in ("clean", *STRESSES):
            result = folder / "evaluations" / f"test_{condition}"
            ready = read_json(result / "READY.json")["artifacts"]
            for name in ("predictions.csv", "metrics.json", "provenance.json"):
                verify_text_artifact(result / name, ready[name])
            frame = read_predictions(result / "predictions.csv", "test")
            provenance = read_json(result / "provenance.json")
            identity = tuple(provenance[field] for field in
                             ("split_fingerprint", "cohort_fingerprint", "checkpoint_sha256"))
            if baseline is None:
                baseline = frame[COHORT_COLUMNS]
                clean_identity = identity
                if set(validation.run_id) & set(frame.run_id):
                    raise ValueError(f"Validation and test runs overlap for {folder.name}")
            if identity != clean_identity:
                raise ValueError(f"Checkpoint or split differs in {result}")
            assert_same_observations(baseline, frame, result)
            original = read_json(result / "metrics.json")
            window = classification_metrics(frame.label, frame.probability, original["threshold"])
            measures = ("average_precision", "roc_auc", "brier")
            for field in measures:
                if not np.isclose(window[field], original[field], atol=1e-12, rtol=0):
                    raise ValueError(f"Archived {field} does not reproduce in {result}")
            scorer = EventScorer(frame, sites)
            for policy, threshold in (("archived_cutoff", original["threshold"]),
                                      ("bounded_validation", selected)):
                metrics, _ = scorer.score(threshold)
                rows.append({
                    "fold": fold, "seed": seed, "condition": condition, "policy": policy,
                    "threshold": threshold, **{field: window[field] for field in measures},
                    "hits": metrics["true_positive_events"],
                    "false_alerts": metrics["false_positive_events"],
                    "event_recall": metrics["event_recall"],
                    "fa_per_km": metrics["false_alarms_per_km"],
                    "flagged_fraction": metrics["flagged_distance_fraction"],
                })
            inputs.append({"fold": fold, "seed": seed, "condition": condition,
                           "checkpoint_sha256": identity[2], "predictions_sha256": ready["predictions.csv"],
                           "validation_sha256": file_hash(val_path)})
    runs = pd.DataFrame(rows)
    if len(inputs) != 81:
        raise ValueError("Expected nine clean and 72 stress snapshots")
    measures = ["average_precision", "roc_auc", "brier", "hits", "false_alerts",
                "event_recall", "fa_per_km", "flagged_fraction"]
    keys = ["fold", "seed", "policy"]
    clean = runs.loc[runs.condition.eq("clean"), keys + measures]
    paired = runs.merge(clean, on=keys, suffixes=("", "_clean"), validate="many_to_one")
    fields = [f"delta_{metric}" for metric in measures]
    for field, metric in zip(fields, measures, strict=True):
        paired[field] = paired[metric] - paired[f"{metric}_clean"]
    summary = paired.groupby(["policy", "condition"], as_index=False)[measures + fields].mean()
    output.mkdir(parents=True)
    for name, table in (("runs", runs), ("paired", paired), ("summary", summary)):
        write_csv(output / f"{name}.csv", table)
    write_json(output / "protocol.json", {
        "scorer": EVENT_PROTOCOL, "frozen_operating_rule": OPERATING_RULE,
        "reference": "Matched clean snapshot of the same checkpoint and observation cohort.",
        "source": "guruchiwate06/MINI_PROJECT commit 12f871b902f157155e1362ed1a607a0e996730a6",
        "inputs": inputs,
        "output_sha256": {p.name: file_hash(p) for p in sorted(output.glob("*.csv"))},
    })
    print("Verified nine clean and 72 stress prediction archives; produced 162 bounded rescoring rows.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.scorer, args.artifacts, args.output)
