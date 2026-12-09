"""Replay matched detector and RF-fusion workload curves from frozen window scores."""

from argparse import ArgumentParser
from itertools import combinations, product
from pathlib import Path

from sklearn.metrics import average_precision_score

from referral_selection import greedy, ordered_match
from run_referral_optimization import target_positions
from run_spatial_benchmark import (
    BUDGETS, TOLERANCES, FOLLOWUP, REFERENCE, TRAINING, classification_metrics, file_hash, load_fit,
    np, pd, read_json, replay, score_passes, segment_table, validation_weight, write_csv, write_json,
)
from rf_complementarity_replay import PARTNERS

CAMERA_MODELS = ("vision_only_dinov2", "late_fusion_50_50", "late_fusion_val_selected")
FITS = tuple(product(replay.FOLDS, replay.SEEDS))


def available_partners(artifacts, pinned, available_panel):
    missing = {}
    for model in ("rf", *PARTNERS):
        incomplete = []
        for fold, seed in FITS:
            identity = pinned[fold, seed, model]
            run = artifacts / identity["path"]
            evaluation = run / "evaluations" / "test_clean"
            manifest = artifacts / "railvivid_v1" / "splits" / identity["split_fingerprint"][:20]
            required = (
                run / "validation_predictions.csv",
                evaluation / "READY.json",
                evaluation / "predictions.csv",
                evaluation / "provenance.json",
                evaluation / "metrics.json",
                manifest / "READY.json",
                manifest / "manifest.csv",
            )
            absent = [p.relative_to(artifacts).as_posix() for p in required if not p.is_file()]
            if absent:
                incomplete.append(dict(fold=fold, seed=seed, missing_files=absent))
        if incomplete:
            missing[model] = incomplete
    if missing and ("rf" in missing or not available_panel):
        failed = "rf" if "rf" in missing else next(iter(missing))
        example = missing[failed][0]["missing_files"][0]
        details = ", ".join(f"{model}: {len(fits)}/9 incomplete fits" for model, fits in missing.items())
        raise FileNotFoundError(f"Archived input preflight failed ({details}). Example: {example}")
    return tuple(model for model in PARTNERS if model not in missing), missing


def camera_test_scores(trace, archive, expected, fold, seed):
    rows = trace.loc[trace.fold.eq(fold) & trace.seed.eq(seed)]
    scores = []
    for model in CAMERA_MODELS:
        candidate = rows.loc[rows.model.eq(model)].sort_values("window_id").reset_index(drop=True)
        reference = archive.loc[(fold, seed, model)]
        replay.assert_same_observations(expected, candidate, f"camera-only trace {model}, fold {fold}, seed {seed}")
        metrics = classification_metrics(candidate.label, candidate.probability, reference.threshold)
        for archived, key in (("test_ap", "average_precision"), ("test_brier", "brier"), ("test_roc_auc", "roc_auc")):
            if not np.isclose(metrics[key], reference[archived], atol=1e-7, rtol=0):
                raise ValueError(f"Camera trace disagrees with the archived {key} for {model}, fold {fold}, seed {seed}")
        scores.append((model, "archived_camera", candidate.probability.to_numpy(dtype=float)))
    return scores


def verify_history(summary, gold_path, partners=PARTNERS):
    retained = ("rf", *partners)
    baseline = pd.read_csv(gold_path)
    baseline = baseline.loc[baseline.partner.isin(retained)]
    current = summary.loc[summary.partner.isin(retained) & summary.budget.eq(3) & summary.tolerance_m.isin([5.0, 10.0])]
    keys = ["partner", "arm", "passes", "tolerance_m"]
    paired = baseline.merge(current, on=keys, validate="one_to_one")
    if (len(paired) != len(baseline) or len(paired) != 6 * (1 + 3 * len(partners))
            or not np.allclose(paired.matches_mean, paired.mean_matches, rtol=0, atol=1e-12)
            or not np.allclose(paired.segment_ap_mean, paired.segment_average_precision, rtol=0, atol=1e-12)
            or not paired.covered_sites.div(paired.lists).eq(3).all()
            or not paired.referrals.div(paired.lists).eq(3).all()):
        raise ValueError(f"The replay did not reproduce all {len(baseline)} retained historical workload and segment AP cells")
    return len(paired)


def run(artifacts, output, camera_trace=None, available_panel=False):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    archived = FOLLOWUP / "fixed_referral_complementarity_evidence"
    protocol = read_json(archived / "protocol.json")
    pinned = {(p["fold"], p["seed"], p["model"]): p for p in protocol["prediction_inputs"]}
    partners, excluded = available_partners(artifacts, pinned, available_panel)
    print(f"Preflight retained complete model families: rf, {', '.join(partners)}", flush=True)
    for model, incomplete in excluded.items():
        print(f"Excluded {model}: {len(incomplete)}/9 incomplete fits", flush=True)
    gold_path = archived / "summary.csv"
    replay.verify_text_artifact(gold_path, protocol["output_sha256"]["summary.csv"])
    weights_path = FOLLOWUP / "rf_complementarity_evidence" / "weight_selection.csv"
    replay.verify_text_artifact(weights_path, protocol["weight_source_sha256"])
    weights = pd.read_csv(weights_path).set_index(["fold", "seed", "partner"]).selected_rf_weight
    sites_path = artifacts / "railvivid_v1" / "sites.csv"
    replay.verify_text_artifact(sites_path, protocol["sites_sha256"])
    sites = pd.read_csv(sites_path)
    if camera_trace is not None:
        trace = pd.read_csv(camera_trace, float_precision="round_trip")
        trace = trace.loc[trace.partition.eq("test") & trace.evaluation_mode.eq("clean")]
        camera = pd.read_csv(FOLLOWUP / "vision_bounded_evidence" / "bounded_results.csv")
        camera = camera.loc[camera.evaluation_mode.eq("clean")].set_index(["fold", "seed", "model"], verify_integrity=True)
    refs, inputs, outcomes = {}, [], []
    for fold, seed in FITS:
        rf_val, rf_test = load_fit(artifacts, pinned, refs, fold, seed, "rf")
        inputs.append(pinned[fold, seed, "rf"])
        rf = rf_test.probability.to_numpy(dtype=float)
        arms = [("rf", "rf_standalone", rf)]
        for partner in partners:
            partner_val, partner_test = load_fit(artifacts, pinned, refs, fold, seed, partner)
            inputs.append(pinned[fold, seed, partner])
            weight = validation_weight(rf_val, partner_val)
            if not np.isclose(weight, weights.loc[fold, seed, partner], rtol=0, atol=1e-12):
                raise ValueError(f"Archived RF fusion weight mismatch for {partner}, fold {fold}, seed {seed}")
            p = partner_test.probability.to_numpy(dtype=float)
            arms.extend(((partner, "standalone", p),
                         (partner, "fusion_50_50", 0.5 * rf + 0.5 * p),
                         (partner, "fusion_val_selected", weight * rf + (1 - weight) * p)))
        if camera_trace is not None:
            arms.extend(camera_test_scores(trace, camera, rf_test, fold, seed))
        for partner, arm, predictions in arms:
            segments = segment_table(rf_test.assign(probability=predictions), sites, 5.0, 6.0, 18.0)
            runs = sorted(segments.run_id.unique())
            if len(runs) != 3:
                raise ValueError("Expected three held-out passes for each fit")
            for passes in (1, 2, 3):
                for subset in combinations(runs, passes):
                    scores = score_passes(segments, list(subset), "mean")
                    known = scores.label.isin([0, 1])
                    ap = float(average_precision_score(scores.loc[known, "label"], scores.loc[known, "probability"]))
                    x = tuple(scores.chainage_m)
                    q = tuple(scores.probability)
                    targets = target_positions(scores, sites)
                    route_km = float((scores.support_max_m - scores.support_min_m).sum()) / 1000.0
                    for budget in BUDGETS:
                        referrals = tuple(x[i] for i in greedy(x, q, budget, protocol["referral_exclusion_m"]))
                        for tolerance in TOLERANCES:
                            hits, error = ordered_match(referrals, targets, tolerance)
                            outcomes.append(dict(
                                fold=fold, seed=seed, partner=partner, arm=arm, passes=passes,
                                pass_subset="|".join(subset), budget=budget, tolerance_m=tolerance,
                                matches=hits, referrals=len(referrals), covered_sites=len(targets),
                                route_km=route_km, proxy_acquired_km=passes * route_km, segment_ap=ap,
                                localization_total_error_m=error,
                            ))
        print(f"Verified workload fits for fold {fold}, seed {seed}", flush=True)
    results = pd.DataFrame(outcomes)
    if len(inputs) != len(FITS) * (1 + len(partners)) or not results.groupby("fold").route_km.nunique().eq(1).all():
        raise ValueError("Archived input count or matched coverage changed")
    dimensions = ["partner", "arm", "passes", "budget", "tolerance_m"]
    summary = results.groupby(dimensions, as_index=False).agg(
        lists=("matches", "size"), matches=("matches", "sum"), mean_matches=("matches", "mean"),
        referrals=("referrals", "sum"), covered_sites=("covered_sites", "sum"),
        segment_average_precision=("segment_ap", "mean"), mean_support_km=("route_km", "mean"),
        mean_acquired_support_km=("proxy_acquired_km", "mean"),
        total_localization_error_m=("localization_total_error_m", "sum"),
    )
    reference_cells = verify_history(summary, gold_path, partners)
    output.mkdir(parents=True)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "per_list.csv", results)
    write_json(output / "protocol.json", dict(
        archive=REFERENCE, cohort="Previously inspected guarded fold. Common support across all recorded passes.",
        weighting="Draws per fit are equal within pass count. The score is a mean over the selected passes.",
        primary=dict(passes=1, budget=3, tolerance_m=5),
        budgets=BUDGETS, tolerances_m=TOLERANCES, passes=(1, 2, 3),
        reference_cells_reproduced=reference_cells, inputs=inputs,
        panel_mode="available_panel" if available_panel else "strict_full_panel",
        retained_models=("rf", *partners), retained_detector_and_rf_fusion_arms=1 + 3 * len(partners),
        expected_detector_and_rf_fusion_arms=1 + 3 * len(PARTNERS),
        excluded_incomplete_families=excluded,
        camera_trace_status=("three clean camera arms verified against matching archived window traces"
                             if camera_trace is not None else
                             "camera fixed-list arms omitted; public evidence lacks window-level traces"),
        camera_trace_sha256=file_hash(camera_trace) if camera_trace is not None else None,
        runner_sha256=file_hash(Path(__file__)),
        outputs={path.name: file_hash(path) for path in sorted(output.glob("*.csv"))},
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=TRAINING / "artifacts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera-trace", type=Path, help="Optional same-cohort bounded_input_scores.csv.gz")
    parser.add_argument("--available-panel", action="store_true",
                        help="Replay only model families with all nine archived fits. RF is required.")
    args = parser.parse_args()
    run(args.artifacts, args.output, args.camera_trace, args.available_panel)
