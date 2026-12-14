"""Replay a fixed RF/TRACK-OT++ reliability gate on verified Rail-VIVID scores."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

TRAINING = Path(__file__).resolve().parents[1]
FOLLOWUP = TRAINING / "followup"
sys.path[:0] = [str(FOLLOWUP / "bounded_source"), str(FOLLOWUP)]

from railvivid import replay
from railvivid.common import file_hash, read_json, write_csv, write_json
from railvivid.events import EVENT_PROTOCOL, EventScorer
from railvivid.metrics import classification_metrics
from railvivid.repeated import segment_table
from railvivid.spatial_consensus import REFERRAL_EXCLUSION_M, fixed_referrals, score_passes
from rf_complementarity_replay import RF_WEIGHTS, _load_verified_predictions

from reliability_controls import BLOCK_M, PERMUTATION_SEEDS, score_controls

REFERENCE = "20c58f2be351b9f48cdad1021fc06bcb21c71dee"
FULL = "track_ot_multifold"
SIMPLE = ("tcn", "track_ot_generic_ot", "track_ot_no_drift")
CONDITIONS = ("clean", "missing_vision", "shift_minus10", "shift_plus10")
SEGMENT_M = 5.0
TOLERANCES_M = (5.0, 10.0)
BUDGETS = (1, 2, 3, 5, 10)


def auxiliary_quality(available, mass, spread):
    """Convert transport spread to an uncalibrated reliability proxy."""
    if not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError("Invalid transport mass")
    valid = available & (mass > 1e-5) & np.isfinite(spread) & (spread >= 0)
    quality = np.zeros_like(spread, dtype=float)
    quality[valid] = np.exp(-spread[valid] / SEGMENT_M)
    return quality


def quality_from_predictions(frame):
    return auxiliary_quality(
        frame.vision_available.eq(True).to_numpy(),
        frame.match_mass.to_numpy(dtype=float),
        frame.correspondence_std_m.to_numpy(dtype=float),
    )


def adaptive_scores(rf, auxiliary, quality):
    weight = 0.5 * quality
    return rf + weight * (auxiliary - rf)


def validation_weight(rf, partner):
    known = rf.label.isin([0, 1])
    labels = rf.loc[known, "label"]
    a = rf.loc[known, "probability"].to_numpy()
    b = partner.loc[known, "probability"].to_numpy()
    return max(RF_WEIGHTS, key=lambda w: average_precision_score(labels, w * a + (1 - w) * b))


def channel_snapshot(artifacts, provenance, clean, condition):
    evaluation = artifacts / provenance["path"] / "evaluations" / f"test_{condition}"
    ready = read_json(evaluation / "READY.json")["artifacts"]
    for name in ("predictions.csv", "provenance.json", "metrics.json"):
        replay.verify_text_artifact(evaluation / name, ready[name])
    identity = read_json(evaluation / "provenance.json")
    reference = read_json(evaluation.parent / "test_clean" / "provenance.json")
    keys = ("experiment_fingerprint", "checkpoint_sha256", "cohort_fingerprint", "split_fingerprint")
    if any(identity[key] != reference[key] for key in keys):
        raise ValueError(f"Detector or cohort identity differs in {evaluation}")
    stressed = replay.read_predictions(evaluation / "predictions.csv", "test")
    replay.assert_same_observations(clean, stressed, str(evaluation))
    return stressed, ready["predictions.csv"]


def run(artifacts, output, *, controls=False):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    baseline_dir = FOLLOWUP / "fixed_referral_complementarity_evidence"
    archived_protocol = read_json(baseline_dir / "protocol.json")
    expected = {
        (p["fold"], p["seed"], p["model"]): p
        for p in archived_protocol["prediction_inputs"]
    }
    helpers = dict(
        read_json=read_json, file_hash=file_hash,
        verify_text_artifact=replay.verify_text_artifact,
        read_predictions=replay.read_predictions,
        assert_same_observations=replay.assert_same_observations,
        classification_metrics=classification_metrics, COHORT_COLUMNS=replay.COHORT_COLUMNS,
        WINDOW_METRICS=replay.WINDOW_METRICS,
    )
    sites_path = artifacts / "railvivid_v1" / "sites.csv"
    replay.verify_text_artifact(sites_path, archived_protocol["sites_sha256"])
    sites = pd.read_csv(sites_path)
    refs, inputs, stress_inputs = {}, [], []
    results, per_site = [], []
    weights, permutations = [], []
    budgets = (3,) if controls else BUDGETS
    tolerances = (5.0,) if controls else TOLERANCES_M
    for fold, seed in product(replay.FOLDS, replay.SEEDS):
        fitted = {}
        for model in ("rf", FULL, *SIMPLE):
            val, test, provenance = _load_verified_predictions(artifacts, model, fold, seed, refs, helpers)
            pinned = expected[(fold, seed, model)]
            for key, value in pinned.items():
                if key in ("manifest_sha256", "validation_sha256"):
                    path = (artifacts / "railvivid_v1" / "splits" / pinned["split_fingerprint"][:20] / "manifest.csv"
                            if key == "manifest_sha256" else artifacts / pinned["path"] / "validation_predictions.csv")
                    replay.verify_text_artifact(path, value)
                elif provenance[key] != value:
                    raise ValueError(f"Pinned {key} differs on fold {fold}, seed {seed}, {model}")
            fitted[model] = (val, test)
            inputs.append(pinned)

        rf_val, rf_test = fitted["rf"]
        p_rf = rf_test.probability.to_numpy()
        simple_arms = {"rf": p_rf}
        for model in SIMPLE:
            val, test = fitted[model]
            w = validation_weight(rf_val, val)
            p = test.probability.to_numpy()
            simple_arms[model] = p
            simple_arms[f"rf_{model}_equal"] = 0.5 * (p_rf + p)
            simple_arms[f"rf_{model}_validation"] = w * p_rf + (1 - w) * p
        full_val, full_clean = fitted[FULL]
        full_w = validation_weight(rf_val, full_val)
        if controls:
            development_quality = quality_from_predictions(full_val)

        for condition in CONDITIONS:
            if condition == "clean":
                full = full_clean
            else:
                full, digest = channel_snapshot(artifacts, expected[(fold, seed, FULL)], full_clean, condition)
                stress_inputs.append(dict(fold=fold, seed=seed, condition=condition, prediction_sha256=digest))
            quality = quality_from_predictions(full)
            p_full = full.probability.to_numpy()
            arms = {**simple_arms, "rf_local_mean": p_rf,
                    "full": p_full, "rf_full_equal": 0.5 * (p_rf + p_full),
                    "rf_full_validation": full_w * p_rf + (1 - full_w) * p_full,
                    "availability_only": adaptive_scores(p_rf, p_full, (quality > 0).astype(float)),
                    "rail_care": adaptive_scores(p_rf, p_full, quality)}
            if controls:
                extra_arms, calibration, movement = score_controls(
                    p_rf, p_full, development_quality, quality,
                    rf_test.run_id.to_numpy(), rf_test.chainage_m.to_numpy(),
                )
                arms.update(extra_arms)
                arms["rf_tcn_validation_local_mean"] = simple_arms["rf_tcn_validation"]
                context = dict(fold=fold, seed=seed, scenario=condition)
                weights.append(dict(**context, validation_selected_auxiliary_weight=1 - full_w, **calibration))
                permutations.extend(dict(**context, **item) for item in movement)
            for arm, probability in arms.items():
                segments = segment_table(rf_test.assign(probability=probability), sites, SEGMENT_M, 6.0, 18.0)
                runs = sorted(segments.run_id.unique())
                if len(runs) != 3:
                    raise ValueError(f"Expected three held-out traversals, fold {fold}")
                # The fixed-workload comparison knows the route coverage. A sequential
                # policy must use a support mask known before acquisition instead.
                local_arms = ("rf_local_mean", "rf_tcn_validation_local_mean")
                aggregation = "local_mean" if arm in local_arms else "mean"
                for run_id in runs:
                    scores = score_passes(segments, [run_id], aggregation)
                    for budget in budgets:
                        referrals = fixed_referrals(scores, budget)
                        for tolerance in tolerances:
                            metrics, details = EventScorer(referrals, sites, tolerance_m=tolerance).score(1.0, details=True)
                            hits = int(metrics["true_positive_events"])
                            count = hits + int(metrics["false_positive_events"])
                            covered = int(metrics["covered_site_traversals"])
                            if covered != 3 or (budget == 3 and count != budget):
                                raise ValueError("Primary cohort or workload changed")
                            context = dict(fold=fold, seed=seed, run_id=run_id, scenario=condition,
                                           arm=arm, budget=budget, tolerance_m=tolerance)
                            results.append(dict(**context, matches=hits, actual_referrals=count,
                                                covered_sites=covered, route_km=metrics["evaluated_distance_km"]))
                            for row in details.loc[details.site_id.notna()].itertuples(index=False):
                                per_site.append(dict(**context, site_id=int(row.site_id),
                                                     matched=int(row.status == "true_positive"), error_m=row.error_m))

    rows = pd.DataFrame(results)
    if not rows.groupby("fold").route_km.nunique().eq(1).all():
        raise ValueError("Route coverage differs across comparisons")
    outcomes = pd.DataFrame(per_site)
    endpoints = ["scenario", "arm", "budget", "tolerance_m"]
    summary = rows.groupby(endpoints, as_index=False).agg(
        matches=("matches", "sum"), actual_referrals=("actual_referrals", "sum"),
        covered_site_opportunities=("covered_sites", "sum"), inspection_lists=("matches", "size"),
    )
    summary["matches_per_list"] = summary.matches / summary.inspection_lists
    summary["precision_at_budget"] = summary.matches / (summary.budget * summary.inspection_lists)
    summary["recovery_rate"] = summary.matches / summary.covered_site_opportunities
    sites_summary = outcomes.groupby(endpoints + ["fold", "site_id"], as_index=False).agg(
        matched=("matched", "sum"), observations=("matched", "size"),
        mean_localization_error_m=("error_m", "mean"),
    )

    # Check the new runner against published clean comparators before emitting outputs.
    old = pd.read_csv(baseline_dir / "summary.csv").set_index(["partner", "arm", "passes", "tolerance_m"])
    clean = summary.loc[summary.scenario.eq("clean") & summary.budget.eq(3)]
    arm_map = {"rf": ("rf", "rf_standalone"), "full": (FULL, "standalone"),
               "rf_full_equal": (FULL, "fusion_50_50"), "rf_full_validation": (FULL, "fusion_val_selected")}
    for model in SIMPLE:
        arm_map[model] = (model, "standalone")
        arm_map[f"rf_{model}_equal"] = (model, "fusion_50_50")
        arm_map[f"rf_{model}_validation"] = (model, "fusion_val_selected")
    for row in clean.itertuples(index=False):
        if row.arm in arm_map:
            known = old.loc[(*arm_map[row.arm], 1, row.tolerance_m), "matches_mean"]
            if not np.isclose(known, row.matches_per_list, atol=1e-12, rtol=0):
                raise ValueError(f"Archived comparator failed to reproduce: {row.arm}, {row.tolerance_m} m")
    missing = rows.loc[rows.scenario.eq("missing_vision") & rows.arm.isin(["rf", "rail_care"])]
    index = ["fold", "seed", "run_id", "budget", "tolerance_m"]
    metrics = ["matches", "actual_referrals", "covered_sites", "route_km"]
    reference = missing.loc[missing.arm.eq("rf")].set_index(index)[metrics].sort_index()
    fallback = missing.loc[missing.arm.eq("rail_care")].set_index(index)[metrics].sort_index()
    if not reference.equals(fallback):
        raise ValueError("RF fallback differs with image input removed")

    tables = dict(by_list=rows, site_outcomes=outcomes, summary=summary, by_site=sites_summary)
    control_protocol = {}
    if controls:
        v0 = FOLLOWUP.parent / "rail_care" / "evidence"
        v0_protocol = read_json(v0 / "protocol.json")
        replay.verify_text_artifact(v0 / "summary.csv", v0_protocol["outputs"]["summary.csv"])
        v0_summary = pd.read_csv(v0 / "summary.csv")
        matched = v0_summary.merge(summary, on=endpoints, suffixes=("_v0", "_v01"), validate="one_to_one")
        if len(matched) != 16 * len(CONDITIONS) or not matched.matches_v0.equals(matched.matches_v01):
            raise ValueError("Original v0 primary-setting results did not reproduce")

        calibration = pd.DataFrame(weights)
        movement = pd.DataFrame(permutations)
        perm_totals = summary.loc[summary.arm.str.startswith("block_permuted_"), ["scenario", "arm", "matches"]].copy()
        perm_totals["permutation_seed"] = perm_totals.arm.str.rsplit("_", n=1).str[-1].astype(int)
        observed = summary.loc[summary.arm.eq("rail_care")].set_index("scenario").matches
        perm_totals["adaptive_matches"] = perm_totals.scenario.map(observed)
        perm_totals["adaptive_minus_permuted"] = perm_totals.adaptive_matches - perm_totals.matches
        moved_totals = movement.groupby(["scenario", "permutation_seed"], as_index=False).moved_windows.sum()
        perm_totals = perm_totals.merge(moved_totals, on=["scenario", "permutation_seed"], validate="one_to_one")
        perm_totals["available_windows"] = perm_totals.scenario.map(
            calibration.groupby("scenario").test_available_windows.sum()
        )
        tables.update(calibration=calibration, permutation_outcomes=perm_totals.drop(columns="arm"))
        control_protocol = dict(
            block_width_m=BLOCK_M, permutation_seeds=PERMUTATION_SEEDS,
            permutation_rule="Within each traversal and scenario, shuffle weights in same-size 20 m blocks of eligible windows.",
            constant_dev_weight_rule="Per-fit mean auxiliary weight over all development windows including zeros.",
            constant_validation_weight_rule="Existing validation-only average-precision grid, ties favor RF.",
            test_matched_diagnostics="Post-hoc mean weights with and without availability masking, computed without test labels.",
            reference_v0_summary_sha256=v0_protocol["outputs"]["summary.csv"],
            control_source_sha256=file_hash(Path(__file__).with_name("reliability_controls.py")),
        )

    output.mkdir(parents=True)
    for name, table in tables.items():
        write_csv(output / f"{name}.csv", table)
    write_json(output / "protocol.json", dict(
        archived_reference=REFERENCE, scorer=EVENT_PROTOCOL, segment_m=SEGMENT_M,
        exclusion_m=REFERRAL_EXCLUSION_M, quality_formula="exp(-correspondence_std_m/5) if valid",
        primary=dict(passes=1, tolerance_m=5.0, budget=3, scenario="clean"),
        budgets=budgets, tolerances_m=tolerances, scenarios=CONDITIONS, **control_protocol,
        inputs=inputs, stress_inputs=stress_inputs, sites_sha256=archived_protocol["sites_sha256"],
        runner_sha256=file_hash(Path(__file__)),
        outputs={path.name: file_hash(path) for path in sorted(output.glob("*.csv"))},
    ))
    print(clean.loc[clean.tolerance_m.eq(5), ["arm", "matches", "covered_site_opportunities"]].to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=TRAINING / "artifacts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--controls", action="store_true", help="Run the v0.1 controls at the primary workload.")
    args = parser.parse_args()
    run(args.artifacts, args.output, controls=args.controls)
