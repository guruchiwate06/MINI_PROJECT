"""Ablate spatial score processing on the guarded Rail-VIVID inspection lists."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

from run_fusion import (
    FOLLOWUP, FULL, REFERENCE, SEGMENT_M, TRAINING, EventScorer, _load_verified_predictions,
    adaptive_scores, classification_metrics, file_hash, fixed_referrals, np, pd,
    quality_from_predictions, read_json, replay, score_passes, segment_table,
    validation_weight, write_csv, write_json,
)
from railvivid.spatial_consensus import _local_scores, _nearby

ORIGINS = tuple(i / 2 for i in range(10))
BUDGETS = (1, 2, 3, 5, 10)
TOLERANCES = (5.0, 10.0, 15.0)
SMOOTH_RADIUS_M = 10.0


def process_scores(scores, method):
    if method in ("mean", "local_mean"):
        return scores
    position = scores.chainage_m.to_numpy()
    lower = scores.support_min_m.to_numpy()
    upper = scores.support_max_m.to_numpy()
    components = np.r_[0, np.cumsum(lower[1:] > upper[:-1] + 1e-6)]
    probability = scores.probability.to_numpy()
    if method == "contrast_only":
        changed = _local_scores(probability[None, :], position, components, raw_weight=0.0)[0]
    elif method == "moving_average":
        changed = np.array([probability[_nearby(position, components, i, SMOOTH_RADIUS_M)].mean()
                            for i in range(len(scores))])
    else:
        raise ValueError(f"Unknown score treatment: {method}")
    return scores.assign(probability=changed)


def load_fit(artifacts, expected, refs, fold, seed, model):
    helpers = dict(read_json=read_json, file_hash=file_hash,
                   verify_text_artifact=replay.verify_text_artifact,
                   read_predictions=replay.read_predictions,
                   assert_same_observations=replay.assert_same_observations,
                   classification_metrics=classification_metrics, COHORT_COLUMNS=replay.COHORT_COLUMNS,
                   WINDOW_METRICS=replay.WINDOW_METRICS)
    val, test, provenance = _load_verified_predictions(artifacts, model, fold, seed, refs, helpers)
    pinned = expected[(fold, seed, model)]
    validation = artifacts / pinned["path"] / "validation_predictions.csv"
    manifest = artifacts / "railvivid_v1" / "splits" / pinned["split_fingerprint"][:20] / "manifest.csv"
    replay.verify_text_artifact(validation, pinned["validation_sha256"])
    replay.verify_text_artifact(manifest, pinned["manifest_sha256"])
    verified_keys = ("path", "split_fingerprint", "cohort_fingerprint", "test_published_sha256",
                     "metrics_published_sha256")
    if any(pinned[k] != provenance[k] for k in verified_keys):
        raise ValueError(f"Pinned prediction identity differs on fold {fold}, seed {seed}, {model}")
    return val, test


def run(artifacts, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    reference = read_json(FOLLOWUP / "fixed_referral_complementarity_evidence" / "protocol.json")
    expected = {(p["fold"], p["seed"], p["model"]): p for p in reference["prediction_inputs"]}
    sites_path = artifacts / "railvivid_v1" / "sites.csv"
    replay.verify_text_artifact(sites_path, reference["sites_sha256"])
    sites = pd.read_csv(sites_path)
    refs, rows, site_rows, inputs = {}, [], [], []
    for fold, seed in product(replay.FOLDS, replay.SEEDS):
        fitted = {model: load_fit(artifacts, expected, refs, fold, seed, model)
                  for model in ("rf", "tcn", FULL)}
        inputs.extend(expected[fold, seed, model] for model in fitted)
        rf_val, rf_test = fitted["rf"]
        tcn_val, tcn_test = fitted["tcn"]
        _, full_test = fitted[FULL]
        rf = rf_test.probability.to_numpy()
        full = full_test.probability.to_numpy()
        w = validation_weight(rf_val, tcn_val)
        rf_tcn = w * rf + (1.0 - w) * tcn_test.probability.to_numpy()
        arms = {
            "rf": (rf, "mean"),
            "rf_local": (rf, "local_mean"),
            "rf_tcn": (rf_tcn, "mean"),
            "rf_tcn_local": (rf_tcn, "local_mean"),
            "rf_tcn_moving_average": (rf_tcn, "moving_average"),
            "rf_tcn_contrast_only": (rf_tcn, "contrast_only"),
            "track_ot_full": (full, "mean"),
            "rail_care": (adaptive_scores(rf, full, quality_from_predictions(full_test)), "mean"),
        }
        run_info = rf_test.groupby("run_id")[["target_speed_kmh", "direction"]].first()
        for origin in ORIGINS:
            settings = tuple(product(BUDGETS, TOLERANCES)) if origin == 0 else ((3, 5.0),)
            for arm, (probability, method) in arms.items():
                segments = segment_table(rf_test.assign(probability=probability), sites, SEGMENT_M,
                                         6.0, 18.0, origin_m=origin)
                runs = sorted(segments.run_id.unique())
                if len(runs) != 3:
                    raise ValueError(f"Expected three held-out traversals on fold {fold}")
                for run_id in runs:
                    aggregation = "local_mean" if method == "local_mean" else "mean"
                    scores = process_scores(score_passes(segments, [run_id], aggregation), method)
                    for budget, tolerance in settings:
                        referrals = fixed_referrals(scores, budget)
                        metrics, locations = EventScorer(referrals, sites, tolerance_m=tolerance).score(1.0, details=True)
                        count = int(metrics["true_positive_events"] + metrics["false_positive_events"])
                        if budget == 3 and count != budget:
                            raise ValueError(f"Could not fill the primary inspection list on fold {fold}")
                        key = dict(fold=fold, seed=seed, run_id=run_id, origin_m=origin,
                                   arm=arm, budget=budget, tolerance_m=tolerance)
                        covered = locations.loc[locations.site_id.notna()]
                        rows.append(dict(
                            **key, matches=int(metrics["true_positive_events"]), actual_referrals=count,
                            covered_sites=int(metrics["covered_site_traversals"]),
                            route_km=float(metrics["evaluated_distance_km"]),
                            direction=run_info.loc[run_id, "direction"],
                            target_speed_kmh=run_info.loc[run_id, "target_speed_kmh"],
                            covered_ids=frozenset(covered.site_id.astype(int)),
                            matched_ids=frozenset(covered.loc[covered.status.eq("true_positive"), "site_id"].astype(int)),
                        ))
                        for row in covered.itertuples(index=False):
                            site_rows.append(dict(**key, site_id=int(row.site_id),
                                                  matched=int(row.status == "true_positive")))

    common = {}
    for row in rows:
        fold = row["fold"]
        common[fold] = common.get(fold, row["covered_ids"]) & row["covered_ids"]
    for row in rows:
        row["common_matches"] = len(row.pop("matched_ids") & common[row["fold"]])
        row["common_site_opportunities"] = len(common[row["fold"]])
        row.pop("covered_ids")
    if any(len(sites) == 0 for sites in common.values()):
        raise ValueError("At least one fold lost all its covered sites across grid origins")
    outcomes = pd.DataFrame(rows)
    if not outcomes.groupby(["fold", "seed", "run_id", "origin_m"]).route_km.nunique().eq(1).all():
        raise ValueError("Matched methods differ in route coverage")
    site_results = pd.DataFrame(site_rows)
    dimensions = ["origin_m", "arm", "budget", "tolerance_m"]
    columns = dict(
        lists=("matches", "size"), matches=("matches", "sum"), covered_sites=("covered_sites", "sum"),
        referrals=("actual_referrals", "sum"), common_matches=("common_matches", "sum"),
        common_site_opportunities=("common_site_opportunities", "sum"),
    )
    summary = outcomes.groupby(dimensions, as_index=False).agg(**columns)
    primary = outcomes.loc[outcomes.origin_m.eq(0) & outcomes.budget.eq(3) & outcomes.tolerance_m.eq(5)]
    conditions = primary.groupby(["arm", "direction", "target_speed_kmh"], as_index=False).agg(**columns)
    by_site = site_results.groupby(dimensions + ["fold", "site_id"], as_index=False).agg(
        observations=("matched", "size"), matches=("matched", "sum"),
    )
    for expected_arm, hits in dict(rf=28, rf_tcn=36, rf_local=35, rf_tcn_local=42, track_ot_full=10,
                                   rail_care=28).items():
        selected = primary.loc[primary.arm.eq(expected_arm)]
        if selected.matches.sum() != hits or selected.covered_sites.sum() != 81:
            raise ValueError(f"The original primary benchmark did not reproduce for {expected_arm}")
    output.mkdir(parents=True)
    for name, table in dict(summary=summary, by_site=by_site, speed_direction=conditions).items():
        write_csv(output / f"{name}.csv", table)
    write_json(output / "protocol.json", dict(
        archive=REFERENCE, part="guarded test", segment_m=SEGMENT_M, origins_m=ORIGINS, budgets=BUDGETS,
        tolerances_m=TOLERANCES, moving_average_radius_m=SMOOTH_RADIUS_M, inputs=inputs,
        shared_covered_sites={fold: sorted(ids) for fold, ids in common.items()},
        runner_sha256=file_hash(Path(__file__)),
        outputs={path.name: file_hash(path) for path in sorted(output.glob("*.csv"))},
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=TRAINING / "artifacts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.artifacts, args.output)
