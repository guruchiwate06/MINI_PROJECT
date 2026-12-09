"""Run frozen Rail-VIVID physical feature controls on matched archive support."""

from argparse import ArgumentParser
from itertools import combinations, product
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_fusion import (
    FOLLOWUP, SEGMENT_M, TRAINING, EventScorer, file_hash, fixed_referrals,
    np, pd, read_json, replay, score_passes, segment_table, write_csv, write_json,
)

BUDGETS = (1, 2, 3, 5, 10)
TOLERANCES_M = (5.0, 10.0, 15.0)
ANCHOR_SEED = 42
SCALARS = {
    "axle_rms": ((2, 4), "rms", "mean"),
    "bogie_rms": ((1, 3), "rms", "mean"),
    "body_rms": ((5, 6), "rms", "mean"),
    "axle_peak_to_peak": ((2, 4), "peak_to_peak", "max"),
    "axle_bogie_crest": ((1, 2, 3, 4), "crest_factor", "max"),
    "axle_high_band_fraction": ((2, 4), "band_energy_high", "mean"),
}


def physical_scores(train, test, columns):
    scores, transform = {}, {}
    for name, (channels, feature, reducer) in SCALARS.items():
        fields = [f"Channel{channel}_{feature}" for channel in channels]
        observed = getattr(train[fields], reducer)(axis=1)
        q25, center, q75 = observed.quantile([0.25, 0.5, 0.75])
        scale = max(float(q75 - q25), 1e-12)
        values = getattr(test[fields], reducer)(axis=1)
        z = np.clip((values.to_numpy() - center) / scale, -40.0, 40.0)
        scores[name] = 1.0 / (1.0 + np.exp(-z))
        transform[name] = dict(center=float(center), interquartile_range=scale)

    fit = train.loc[train.eligible_supervised & train.label.isin((0, 1))]
    if set(fit.label) != {0, 1}:
        raise ValueError("Both classes must occur in the guarded training split")
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, class_weight="balanced", solver="lbfgs", max_iter=2000,
    ))
    model.fit(fit[columns], fit.label)
    scores["logistic_66_features"] = model.predict_proba(test[columns])[:, 1]
    return scores, transform, len(fit)


def run(artifacts, output):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    prepared = artifacts / "railvivid_v1"
    reference_path = FOLLOWUP / "fixed_referral_complementarity_evidence" / "protocol.json"
    reference = read_json(reference_path)
    sites_path = prepared / "sites.csv"
    replay.verify_text_artifact(sites_path, reference["sites_sha256"])
    sites = pd.read_csv(sites_path)

    features_path = prepared / "statistics" / "features.csv"
    feature_ready = read_json(features_path.with_name("READY.json"))
    if feature_ready["data_fingerprint"] != read_json(prepared / "READY.json")["data_fingerprint"]:
        raise ValueError("Feature cache and prepared dataset disagree")
    replay.verify_text_artifact(features_path, feature_ready["features_sha256"])
    features = pd.read_csv(features_path)
    columns = feature_ready["columns"]
    if (len(features) != feature_ready["rows"] or len(columns) != 66
            or features.window_id.isna().any() or features.window_id.duplicated().any()
            or not np.isfinite(features[columns]).all().all()):
        raise ValueError("Unexpected features cache")

    pins = {p["fold"]: p for p in reference["prediction_inputs"]
            if p["model"] == "rf" and p["seed"] == ANCHOR_SEED}
    outcomes, locations, ap_rows, inputs = [], [], [], {}
    for fold in replay.FOLDS:
        pin = pins[fold]
        manifest_path = prepared / "splits" / pin["split_fingerprint"][:20] / "manifest.csv"
        replay.verify_text_artifact(manifest_path, pin["manifest_sha256"])
        manifest = pd.read_csv(manifest_path, float_precision="round_trip")
        prediction_path = artifacts / pin["path"] / "evaluations" / "test_clean" / "predictions.csv"
        replay.verify_text_artifact(prediction_path, pin["test_published_sha256"])
        archive = replay.read_predictions(prediction_path, "test")
        joined = manifest.merge(features, on="window_id", how="left", validate="one_to_one")
        if joined[columns].isna().any().any():
            raise ValueError(f"Missing features for fold {fold}")
        train = joined.loc[joined.partition.eq("train")]
        test = joined.loc[joined.partition.eq("test")].sort_values("window_id").reset_index(drop=True)
        replay.assert_same_observations(archive, test, f"physics fold {fold}")
        if set(train.run_id).intersection(test.run_id):
            raise ValueError(f"Training and test traversals overlap in fold {fold}")
        arms, transform, labeled_train_n = physical_scores(train, test, columns)
        arms["archived_rf_seed42"] = archive.probability.to_numpy()
        known = test.label.isin((0, 1))
        inputs[fold] = dict(manifest_sha256=pin["manifest_sha256"],
                            rf_test_sha256=pin["test_published_sha256"],
                            supervised_train_windows=labeled_train_n,
                            unsupervised_train_windows=len(train), scalar_calibration=transform)
        geometry = None
        for arm, scores in arms.items():
            ap_rows.append(dict(fold=fold, arm=arm, evaluated_windows=int(known.sum()),
                                positive_windows=int(test.loc[known, "label"].sum()),
                                average_precision=average_precision_score(test.loc[known, "label"], scores[known])))
            segments = segment_table(archive.assign(probability=scores), sites, SEGMENT_M, 6.0, 18.0)
            support = segments[["run_id", "segment", "support_min_m", "support_max_m"]]
            if geometry is None:
                geometry = support
            elif not geometry.equals(support):
                raise ValueError(f"Unequal support for physical controls in fold {fold}")
            runs = sorted(segments.run_id.unique())
            if len(runs) != 3:
                raise ValueError(f"Expected three held-out traversals in fold {fold}")
            for pass_count in (1, 2, 3):
                for subset in combinations(runs, pass_count):
                    positions = score_passes(segments, list(subset), "mean")
                    for budget, tolerance in product(BUDGETS, TOLERANCES_M):
                        referrals = fixed_referrals(positions, budget)
                        scorer = EventScorer(referrals, sites, tolerance_m=tolerance)
                        metrics, details = scorer.score(1.0, details=True)
                        matches = int(metrics["true_positive_events"])
                        submitted = int(metrics["false_positive_events"]) + matches
                        if budget == 3 and submitted != budget:
                            raise ValueError(f"Primary list underfilled in fold {fold}, arm {arm}")
                        key = dict(fold=fold, arm=arm, passes=pass_count, budget=budget,
                                   tolerance_m=tolerance)
                        outcomes.append(dict(**key, pass_subset="|".join(subset), matches=matches,
                                             covered_sites=int(metrics["covered_site_traversals"]),
                                             referrals=submitted, km=metrics["evaluated_distance_km"]))
                        for detail in details.loc[details.site_id.notna()].itertuples(index=False):
                            locations.append(dict(**key, site_id=int(detail.site_id),
                                                  matched=int(detail.status == "true_positive")))
        print(f"Verified fold {fold} on the archived cohort", flush=True)

    per_list = pd.DataFrame(outcomes)
    group = ["arm", "passes", "budget", "tolerance_m"]
    summary = per_list.groupby(group, as_index=False).agg(
        lists=("matches", "size"), matches=("matches", "sum"),
        covered_sites=("covered_sites", "sum"), referrals=("referrals", "sum"), km=("km", "sum"),
    )
    site_summary = pd.DataFrame(locations).groupby(group + ["fold", "site_id"], as_index=False).agg(
        opportunities=("matched", "size"), matches=("matched", "sum"),
    )
    output.mkdir(parents=True)
    for name, table in dict(summary=summary, by_site=site_summary, window_ap=pd.DataFrame(ap_rows)).items():
        write_csv(output / f"{name}.csv", table)
    write_json(output / "protocol.json", dict(
        feature_ready_sha256=file_hash(features_path.with_name("READY.json")),
        features_sha256=feature_ready["features_sha256"], extractor_sha256=feature_ready["extractor_sha256"],
        archive_protocol_sha256=file_hash(reference_path), sites_sha256=reference["sites_sha256"],
        runner_sha256=file_hash(Path(__file__)), fold_inputs=inputs, physical_arms=SCALARS,
        scalar_rule="Training-window median and IQR, logistic transform, fixed high-tail priority",
        logistic_rule="Training eligible binary windows only, standardized 66 features, balanced C=1",
        acquisition="All subsets of each three-pass held-out pool with common eligible support",
        segment_m=SEGMENT_M, origin_m=0, separation_m=20, rf_seed=ANCHOR_SEED,
        budgets=BUDGETS, tolerances_m=TOLERANCES_M,
        interpretation="One deterministic physical fit per fold. No model-seed replication.",
        outputs={path.name: file_hash(path) for path in sorted(output.glob("*.csv"))},
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=TRAINING / "artifacts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.artifacts, args.output)
