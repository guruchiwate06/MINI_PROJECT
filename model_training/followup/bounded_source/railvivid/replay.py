"""Regenerate the published Rail-VIVID benchmark from saved predictions."""
import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .common import file_hash, read_json, write_csv, write_json
from .errors import DataIntegrityError
from .events import EVENT_MAX_ANCHOR_SPAN_M, EVENT_PROTOCOL, EventScorer
from .metrics import classification_metrics, score_thresholds, select_threshold


DETECTORS = ("rf", "cnn", "tcn", "ssl_tcn")
TRACK_VARIANTS = ("full_recovered", "vibration", "generic_ot", "no_drift", "no_cross_run")
FOLDS = (1, 2, 3)
SEEDS = (42, 43, 44)
OPERATING_RULE = {
    "threshold": "false_alarm_budget",
    "false_alarm_budget_per_km": 1.0,
    "event_tolerance_m": 10.0,
    "event_merge_gap_m": 5.0,
}
POLICIES = ("false_alarm_budget", "max_f1")
RETROSPECTIVE_BUDGETS = (0.0, 1.0, 3.0, 5.0, 10.0)
COHORT_COLUMNS = ["window_id", "run_id", "label", "site_id", "chainage_m", "support_min_m", "support_max_m"]
WINDOW_METRICS = ("average_precision", "roc_auc", "f1", "brier")
EVENT_COUNTS = (
    "true_positive_events", "false_positive_events", "false_negative_events",
    "evaluated_distance_km", "event_recall", "false_alarms_per_km",
    "flagged_anchors", "flagged_distance_km", "flagged_distance_fraction",
    "max_observed_alert_anchor_span_m",
)


def verify_text_artifact(path, expected_sha256):
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    for representation, content in (("as_read", raw), ("lf", lf), ("crlf", lf.replace(b"\n", b"\r\n"))):
        if hashlib.sha256(content).hexdigest() == expected_sha256:
            return representation
    raise DataIntegrityError(f"Published hash mismatch: {path}")


def read_predictions(path, partition):
    frame = pd.read_csv(path, float_precision="round_trip")
    if frame.window_id.isna().any() or frame.window_id.duplicated().any():
        raise DataIntegrityError(f"Invalid window IDs in {path}")
    if set(frame.partition) != {partition} or not frame.label.isin([-1, 0, 1]).all():
        raise DataIntegrityError(f"Wrong partition or labels in {path}")
    return frame.sort_values("window_id").reset_index(drop=True)


def assert_same_observations(expected, observed, where):
    metadata = COHORT_COLUMNS[:4]
    spatial = COHORT_COLUMNS[4:]
    if not expected[metadata].equals(observed[metadata]) or not np.allclose(
        expected[spatial], observed[spatial], rtol=0.0, atol=1e-9
    ):
        raise DataIntegrityError(f"Window cohort mismatch: {where}")


def _runs():
    for fold, method, seed in product(FOLDS, DETECTORS, SEEDS):
        yield fold, method, seed, Path("experiments") / f"fold{fold}_{method}_s{seed}"
    for variant in TRACK_VARIANTS:
        yield 1, f"track_ot_{variant}", 42, Path("track_ot") / f"track_ot_pp_fold1_{variant}_s42"


def replay(artifacts, output, *, froc=True):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    prepared = artifacts / "railvivid_v1"
    sites_hash = read_json(prepared / "READY.json")["artifacts"]["sites.csv"]
    verify_text_artifact(prepared / "sites.csv", sites_hash)
    sites = pd.read_csv(prepared / "sites.csv")
    cohort_refs = {}
    inputs, operating, rows, site_rows, curve_rows = [], [], [], [], []
    for fold, model, seed, relative in _runs():
        run = artifacts / relative
        evaluation = run / "evaluations" / "test_clean"
        published = read_json(evaluation / "READY.json")["artifacts"]
        verified_artifacts = ("predictions.csv", "provenance.json", "metrics.json")
        for name in verified_artifacts:
            verify_text_artifact(evaluation / name, published[name])
        identity = read_json(evaluation / "provenance.json")
        validation_path = run / "validation_predictions.csv"
        validation = read_predictions(validation_path, "validation")
        test = read_predictions(evaluation / "predictions.csv", "test")
        if set(validation.run_id) & set(test.run_id):
            raise DataIntegrityError(f"Validation/test run overlap: {relative}")
        manifest_folder = prepared / "splits" / identity["split_fingerprint"][:20]
        if fold not in cohort_refs:
            meta = read_json(manifest_folder / "READY.json")
            manifest_path = manifest_folder / "manifest.csv"
            verify_text_artifact(manifest_path, meta["manifest_sha256"])
            manifest = pd.read_csv(manifest_path, float_precision="round_trip").sort_values("window_id")
            cohort_refs[fold] = (identity["split_fingerprint"], identity["cohort_fingerprint"], manifest)
        split_digest, cohort_digest, manifest = cohort_refs[fold]
        if (split_digest, cohort_digest) != (identity["split_fingerprint"], identity["cohort_fingerprint"]):
            raise DataIntegrityError(f"Published split/cohort identity differs in Fold {fold}: {relative}")
        for partition, frame in (("validation", validation), ("test", test)):
            expected = manifest.loc[manifest.partition.eq(partition), COHORT_COLUMNS].reset_index(drop=True)
            assert_same_observations(expected, frame, f"{relative} {partition}")
        original = read_json(evaluation / "metrics.json")
        saved_threshold = original["threshold"]
        saved = classification_metrics(test.label, test.probability, saved_threshold)
        if any(not np.isclose(saved[key], original[key], rtol=0.0, atol=1e-12) for key in WINDOW_METRICS):
            raise DataIntegrityError(f"Published window scores failed to reproduce: {relative}")
        context = {"fold": fold, "model": model, "seed": seed}
        inputs.append({
            **context, "artifact": relative.as_posix(), "split_fingerprint": split_digest,
            "test_cohort_fingerprint": cohort_digest,
            "validation_csv_sha256": file_hash(validation_path),
            "published_test_hashes": {name: published[name] for name in verified_artifacts},
        })
        scorer = EventScorer(test, sites)
        validation_scorer = EventScorer(validation, sites)
        policies = {key: select_threshold(validation, sites, {**OPERATING_RULE, "threshold": key}) for key in POLICIES}
        policies["archived_threshold"] = saved_threshold
        row = {
            **context, "test_windows": saved["observations"], "positive_test_windows": saved["positive"],
            "average_precision": saved["average_precision"], "roc_auc": saved["roc_auc"], "brier": saved["brier"],
            "archived_threshold": saved_threshold, "archived_event_recall": original["events"]["event_recall"],
            "archived_false_alarms_per_km": original["events"]["false_alarms_per_km"],
        }
        for policy, threshold in policies.items():
            actual, events = scorer.score(threshold, details=policy == OPERATING_RULE["threshold"])
            val, _ = validation_scorer.score(threshold)
            window = classification_metrics(test.label, test.probability, threshold)
            operating.append({
                **context, "policy": policy, "threshold": threshold, "window_f1": window["f1"],
                "validation_hits": val["true_positive_events"],
                "validation_site_traversals": val["covered_site_traversals"],
                "validation_false_alerts": val["false_positive_events"],
                "validation_false_alerts_per_km": val["false_alarms_per_km"],
                "validation_distance_km": val["evaluated_distance_km"],
                **{key: actual[key] for key in EVENT_COUNTS},
            })
            if events is not None:
                row.update({key: actual[key] for key in EVENT_COUNTS})
                row["validation_threshold"] = threshold
                row["window_f1"] = window["f1"]
                for event in events.to_dict("records"):
                    site_rows.append({**context, **event})
        rows.append(row)
        if froc:
            for threshold in score_thresholds(test.probability):
                actual, _ = scorer.score(threshold)
                curve_rows.append({
                    **context, "test_threshold": threshold, **{key: actual[key] for key in EVENT_COUNTS},
                })

    output.mkdir(parents=True, exist_ok=False)
    results = pd.DataFrame(rows)
    write_csv(output / "runs.csv", results)
    write_csv(output / "operating_points.csv", pd.DataFrame(operating))
    site_events = pd.DataFrame(site_rows)
    write_csv(output / "test_events.csv", site_events)
    covered = site_events.loc[site_events.site_id.notna()].copy()
    covered["hit"] = covered.status.eq("true_positive")
    site_summary = covered.groupby(["fold", "model", "seed", "site_id"], as_index=False).agg(
        hits=("hit", "sum"), traversals=("hit", "size"), recall=("hit", "mean"),
    )
    write_csv(output / "test_sites.csv", site_summary)
    if froc:
        curve = pd.DataFrame(curve_rows)
        write_csv(output / "retrospective_froc.csv", curve)
        matched = []
        for budget in RETROSPECTIVE_BUDGETS:
            eligible = curve.loc[curve.false_alarms_per_km.le(budget)]
            points = eligible.sort_values(
                ["event_recall", "false_alarms_per_km", "flagged_distance_km", "test_threshold"],
                ascending=[False, True, True, False],
            ).drop_duplicates(["fold", "model", "seed"])
            matched.append(points.assign(retrospective_test_budget_per_km=budget))
        write_csv(output / "retrospective_at_budget.csv", pd.concat(matched, ignore_index=True))
    baseline = results.loc[results.model.isin(DETECTORS)]
    aggregation = {
        "fits": ("average_precision", "size"), "ap_mean": ("average_precision", "mean"),
        "ap_sd": ("average_precision", "std"), "event_recall_mean": ("event_recall", "mean"),
        "false_alerts_km_mean": ("false_alarms_per_km", "mean"),
        "flagged_fraction_mean": ("flagged_distance_fraction", "mean"),
    }
    summary = baseline.groupby("model", as_index=False).agg(**aggregation).sort_values("ap_mean", ascending=False)
    write_csv(output / "baseline_summary.csv", summary)
    write_csv(output / "baseline_by_fold.csv", baseline.groupby(["fold", "model"], as_index=False).agg(**aggregation))
    fold_one = results.loc[results.fold.eq(1) & results.seed.eq(42)].sort_values("average_precision", ascending=False)
    write_csv(output / "fold1_comparison.csv", fold_one)
    write_json(output / "protocol.json", {
        "event_protocol": EVENT_PROTOCOL,
        "max_alert_anchor_span_m": EVENT_MAX_ANCHOR_SPAN_M,
        "operating_rule": OPERATING_RULE,
        "froc": "retrospective test thresholds, enumerated at each distinct score and a no-alert endpoint" if froc else None,
        "retrospective_test_budgets_per_km": RETROSPECTIVE_BUDGETS if froc else None,
        "site_table_published_sha256": sites_hash,
        "inputs": inputs,
    })
    return len(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for regenerated tables")
    parser.add_argument("--skip-froc", action="store_true")
    args = parser.parse_args()
    runs = replay(args.artifacts, args.output, froc=not args.skip_froc)
    print(f"Replayed {runs} detector evaluations into {args.output}")


if __name__ == "__main__":
    main()
