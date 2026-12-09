"""Evaluate geometry, acquisition metadata and sensor-mount controls on guarded Rail-VIVID."""

from argparse import ArgumentParser
from pathlib import Path

from run_physics_baselines import (
    ANCHOR_SEED, FOLLOWUP, SEGMENT_M, TOLERANCES_M, TRAINING,
    EventScorer, LogisticRegression, StandardScaler, average_precision_score,
    file_hash, fixed_referrals, make_pipeline, np, pd, read_json, replay,
    score_passes, segment_table, write_csv, write_json,
)

GEOMETRY = ("chainage_m", "latitude", "longitude")
CONDITION = ("target_speed_kmh", "direction_binary")
GROUPS = {"axle": (2, 4), "bogie": (1, 3), "body": (5, 6)}
BUDGET = 3
REFERENCE_ARM = "archived_rf_seed42"


def fields_by_arm(cache_columns):
    arms = dict(logit_geometry=GEOMETRY, logit_condition=CONDITION, logit_geometry_condition=GEOMETRY + CONDITION)
    for name, channels in GROUPS.items():
        fields = tuple(column for column in cache_columns if column.startswith(tuple(f"Channel{c}_" for c in channels)))
        if len(fields) != 22:
            raise ValueError(f"Expected 22 cached features for {name}")
        arms[f"logit_{name}_22_features"] = fields
    return arms


def training_scores(train, test, arms):
    fit = train.loc[train.eligible_supervised & train.label.isin((0, 1))]
    if set(fit.label) != {0, 1}:
        raise ValueError("Expected both binary classes in the eligible training split")
    scores = {}
    for arm, fields in arms.items():
        columns = list(fields)
        inputs = fit[columns]
        checks = test[columns]
        if not np.isfinite(inputs).all().all() or not np.isfinite(checks).all().all():
            raise ValueError(f"Missing or nonfinite features for {arm}")
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", solver="lbfgs", max_iter=2000,
        ))
        model.fit(inputs, fit.label)
        scores[arm] = model.predict_proba(checks)[:, 1]
    return scores, len(fit)


def verify_reference(by_fold, summary):
    archived = Path(__file__).resolve().parent / "evidence" / "physics_baselines"
    protocol = read_json(archived / "protocol.json")
    for name in ("window_ap.csv", "summary.csv"):
        replay.verify_text_artifact(archived / name, protocol["outputs"][name])

    gold_ap = pd.read_csv(archived / "window_ap.csv").query("arm == @REFERENCE_ARM").sort_values("fold")
    found_ap = by_fold.query("arm == @REFERENCE_ARM and tolerance_m == 5").sort_values("fold")
    if len(gold_ap) != 3 or len(found_ap) != 3 or not np.allclose(
        found_ap.average_precision, gold_ap.average_precision, rtol=0, atol=1e-12,
    ):
        raise ValueError("Seed-42 RF fold AP differs from the archived physics comparison")
    gold = pd.read_csv(archived / "summary.csv").query(
        "arm == @REFERENCE_ARM and passes == 1 and budget == @BUDGET"
    ).sort_values("tolerance_m").reset_index(drop=True)
    found = summary.query("arm == @REFERENCE_ARM").sort_values("tolerance_m").reset_index(drop=True)
    fields = ["tolerance_m", "lists", "matches", "covered_sites", "referrals"]
    if len(gold) != 3 or not gold[fields].equals(found[fields]):
        raise ValueError("Seed-42 RF one-pass referral metrics differ from the archived physics comparison")
    return protocol["outputs"]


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
    feature_ready_path = features_path.with_name("READY.json")
    ready = read_json(feature_ready_path)
    if ready["data_fingerprint"] != read_json(prepared / "READY.json")["data_fingerprint"]:
        raise ValueError("Feature cache and prepared dataset disagree")
    replay.verify_text_artifact(features_path, ready["features_sha256"])
    features = pd.read_csv(features_path)
    columns = ready["columns"]
    if len(columns) != 66 or len(features) != ready["rows"] or features.window_id.isna().any():
        raise ValueError("Unexpected features cache")
    arms = fields_by_arm(columns)

    pins = {p["fold"]: p for p in reference["prediction_inputs"]
            if p["model"] == "rf" and p["seed"] == ANCHOR_SEED}
    rows, inputs = [], {}
    for fold in replay.FOLDS:
        pin = pins[fold]
        manifest_path = prepared / "splits" / pin["split_fingerprint"][:20] / "manifest.csv"
        replay.verify_text_artifact(manifest_path, pin["manifest_sha256"])
        manifest = pd.read_csv(manifest_path, float_precision="round_trip")
        manifest["direction_binary"] = manifest.direction.map({"AtoB": 0.0, "BtoA": 1.0})
        prediction_path = artifacts / pin["path"] / "evaluations" / "test_clean" / "predictions.csv"
        replay.verify_text_artifact(prediction_path, pin["test_published_sha256"])
        archive = replay.read_predictions(prediction_path, "test")
        joined = manifest.merge(features[["window_id", *columns]], how="left", on="window_id", validate="one_to_one")
        train = joined.loc[joined.partition.eq("train")]
        test = joined.loc[joined.partition.eq("test")].sort_values("window_id").reset_index(drop=True)
        replay.assert_same_observations(archive, test, f"nuisance controls fold {fold}")
        if set(train.run_id).intersection(test.run_id):
            raise ValueError(f"Training and test traversals overlap in fold {fold}")
        scores, n_fit = training_scores(train, test, arms)
        scores[REFERENCE_ARM] = archive.probability.to_numpy()
        inputs[fold] = dict(pin=pin, eligible_binary_train_windows=n_fit)
        known = test.label.isin((0, 1))
        support = None
        for arm, probabilities in scores.items():
            ap = average_precision_score(test.loc[known, "label"], probabilities[known])
            segments = segment_table(archive.assign(probability=probabilities), sites, SEGMENT_M, 6.0, 18.0)
            geometry = segments[["run_id", "segment", "support_min_m", "support_max_m"]]
            if support is None:
                support = geometry
            if not support.equals(geometry) or segments.run_id.nunique() != 3:
                raise ValueError(f"Unexpected matched route coverage in fold {fold}, arm {arm}")
            for run_id in sorted(segments.run_id.unique()):
                ranked = fixed_referrals(score_passes(segments, [run_id], "mean"), BUDGET)
                for tolerance in TOLERANCES_M:
                    metrics, _ = EventScorer(ranked, sites, tolerance_m=tolerance).score(1.0)
                    hits = int(metrics["true_positive_events"])
                    count = hits + int(metrics["false_positive_events"])
                    sites_covered = int(metrics["covered_site_traversals"])
                    if count != BUDGET or sites_covered != 3:
                        raise ValueError(f"Unexpected K3 list or target count in fold {fold}, arm {arm}")
                    rows.append(dict(
                        fold=fold, arm=arm, tolerance_m=tolerance, matches=hits, referrals=count,
                        covered_sites=sites_covered, average_precision=ap,
                        evaluated_windows=int(known.sum()), positive_windows=int(test.loc[known, "label"].sum()),
                        support_km=metrics["evaluated_distance_km"],
                    ))
        print(f"Verified nuisance control fold {fold} against archived RF", flush=True)

    by_fold = pd.DataFrame(rows).groupby(["fold", "arm", "tolerance_m"], as_index=False).agg(
        lists=("matches", "size"), matches=("matches", "sum"), referrals=("referrals", "sum"),
        covered_sites=("covered_sites", "sum"), average_precision=("average_precision", "first"),
        evaluated_windows=("evaluated_windows", "first"), positive_windows=("positive_windows", "first"),
        support_km=("support_km", "sum"),
    )
    summary = by_fold.groupby(["arm", "tolerance_m"], as_index=False).agg(
        folds=("fold", "size"), lists=("lists", "sum"), matches=("matches", "sum"),
        referrals=("referrals", "sum"), covered_sites=("covered_sites", "sum"),
        average_precision=("average_precision", "mean"), evaluated_windows=("evaluated_windows", "sum"),
        positive_windows=("positive_windows", "sum"), support_km=("support_km", "sum"),
    )
    reference_checks = verify_reference(by_fold, summary)
    output.mkdir(parents=True)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "by_fold.csv", by_fold)
    write_json(output / "protocol.json", dict(
        role="Retrospective train-only nuisance controls on the guarded Rail-VIVID cohorts",
        fold_inputs=inputs, archive_protocol_sha256=file_hash(reference_path),
        sites_sha256=reference["sites_sha256"], feature_ready_sha256=file_hash(feature_ready_path),
        features_sha256=ready["features_sha256"], runner_sha256=file_hash(Path(__file__)),
        rf_reference_output_hashes=reference_checks, features_by_arm=arms, mount_channels=GROUPS,
        direction_encoding={"AtoB": 0, "BtoA": 1},
        fit="Eligible binary train windows, train-only standardization, balanced logistic C=1, one fit per fold",
        ap="Binary held-out window AP. Aggregate is an equal-weight mean of three fold AP values.",
        score_inputs="No site coordinates, IDs, timestamps or run IDs are input features. Target coordinates enter the evaluator.",
        selection="Greedy, score ties favor lower chainage. Common support from all three held-out passes as in archived evaluation.",
        passes=1, segment_m=SEGMENT_M, origin_m=0.0, separation_m=20.0, budget=BUDGET,
        tolerances_m=TOLERANCES_M, rf_seed=ANCHOR_SEED,
        outputs={path.name: file_hash(path) for path in sorted(output.glob("*.csv"))},
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=TRAINING / "artifacts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.artifacts, args.output)
