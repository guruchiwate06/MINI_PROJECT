"""Compare window and site-balanced logistic objectives on frozen Rail-VIVID splits."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

from run_physics_baselines import (
    ANCHOR_SEED, BUDGETS, FOLLOWUP, SEGMENT_M, TOLERANCES_M, TRAINING,
    EventScorer, LogisticRegression, StandardScaler, average_precision_score,
    file_hash, fixed_referrals, make_pipeline, np, pd, read_json, replay,
    score_passes, segment_table, write_csv, write_json,
)


def site_weights(fit):
    positive = fit.label.eq(1)
    sites = fit.loc[positive, "site_id"]
    if sites.empty or sites.isna().any() or positive.all():
        raise ValueError("Expected identified positive sites and eligible negatives")
    mass = len(fit) / 2
    weights = pd.Series(mass / (~positive).sum(), index=fit.index)
    weights.loc[positive] = mass / (sites.nunique() * sites.map(sites.value_counts()))
    if not np.isclose(weights.sum(), len(fit)):
        raise ValueError("Incorrect site-balanced weight normalization")
    return weights.to_numpy()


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
        raise ValueError("Feature and split releases have different data fingerprints")
    replay.verify_text_artifact(features_path, feature_ready["features_sha256"])
    features = pd.read_csv(features_path)
    columns = feature_ready["columns"]
    if (len(columns) != 66 or len(features) != feature_ready["rows"]
            or features.window_id.isna().any() or not np.isfinite(features[columns]).all().all()):
        raise ValueError("Unexpected feature table")
    physics = Path(__file__).resolve().parent / "evidence" / "physics_baselines"
    physics_protocol = read_json(physics / "protocol.json")
    for name in ("window_ap.csv", "summary.csv"):
        replay.verify_text_artifact(physics / name, physics_protocol["outputs"][name])
    gold_ap = pd.read_csv(physics / "window_ap.csv").set_index(["fold", "arm"])
    gold_summary = pd.read_csv(physics / "summary.csv")
    pins = {p["fold"]: p for p in reference["prediction_inputs"]
            if p["model"] == "rf" and p["seed"] == ANCHOR_SEED}
    rows, site_rows, aps, inputs = [], [], [], {}
    reference_arms = {"class_balanced": "logistic_66_features", "archived_rf": "archived_rf_seed42"}

    for fold in replay.FOLDS:
        pin = pins[fold]
        manifest_path = prepared / "splits" / pin["split_fingerprint"][:20] / "manifest.csv"
        prediction_path = artifacts / pin["path"] / "evaluations" / "test_clean" / "predictions.csv"
        replay.verify_text_artifact(manifest_path, pin["manifest_sha256"])
        replay.verify_text_artifact(prediction_path, pin["test_published_sha256"])
        manifest = pd.read_csv(manifest_path, float_precision="round_trip")
        archive = replay.read_predictions(prediction_path, "test")
        joined = manifest.merge(features[["window_id", *columns]], on="window_id", how="left", validate="one_to_one")
        fit = joined.loc[joined.partition.eq("train") & joined.eligible_supervised & joined.label.isin((0, 1))]
        test = joined.loc[joined.partition.eq("test")].sort_values("window_id").reset_index(drop=True)
        replay.assert_same_observations(archive, test, f"Phase II fold {fold}")
        if set(fit.run_id) & set(test.run_id):
            raise ValueError(f"Training and test runs overlap in fold {fold}")
        train_sites = fit.loc[fit.label.eq(1), "site_id"]
        test_sites = test.loc[test.label.eq(1), "site_id"]
        if set(train_sites) & set(test_sites):
            raise ValueError(f"Training and test positive sites overlap in fold {fold}")
        if not np.isfinite(fit[columns]).all().all() or not np.isfinite(test[columns]).all().all():
            raise ValueError(f"Missing features in fold {fold}")
        inputs[fold] = dict(manifest_sha256=pin["manifest_sha256"],
                            rf_test_sha256=pin["test_published_sha256"],
                            eligible_train_windows=len(fit), positive_train_sites=train_sites.value_counts().to_dict())
        scores = {}
        for arm, class_weight in (("unweighted", None), ("class_balanced", "balanced"), ("site_balanced", None)):
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=1.0, class_weight=class_weight, solver="lbfgs", max_iter=2000,
            ))
            fit_options = {"logisticregression__sample_weight": site_weights(fit)} if arm == "site_balanced" else {}
            model.fit(fit[columns], fit.label, **fit_options)
            scores[arm] = model.predict_proba(test[columns])[:, 1]
        scores["archived_rf"] = archive.probability.to_numpy()

        known = test.label.isin((0, 1))
        support = None
        for arm, probabilities in scores.items():
            ap = average_precision_score(test.loc[known, "label"], probabilities[known])
            if arm in reference_arms:
                prior = gold_ap.loc[(fold, reference_arms[arm]), "average_precision"]
                if not np.isclose(ap, prior, rtol=0, atol=1e-12):
                    raise ValueError(f"Archive AP mismatch in fold {fold}, arm {arm}: {ap} vs. {prior}")
            aps.append(dict(fold=fold, arm=arm, average_precision=ap, known_windows=int(known.sum())))
            segments = segment_table(archive.assign(probability=probabilities), sites, SEGMENT_M, 6.0, 18.0)
            geometry = segments[["run_id", "segment", "support_min_m", "support_max_m"]]
            if support is None:
                support = geometry
            if not support.equals(geometry) or segments.run_id.nunique() != 3:
                raise ValueError(f"Unmatched route support in fold {fold}, arm {arm}")
            for run_id in sorted(segments.run_id.unique()):
                positions = score_passes(segments, [run_id], "mean")
                for budget, tolerance in product(BUDGETS, TOLERANCES_M):
                    ranked = fixed_referrals(positions, budget)
                    metrics, details = EventScorer(ranked, sites, tolerance_m=tolerance).score(1.0, details=True)
                    hits = int(metrics["true_positive_events"])
                    count = hits + int(metrics["false_positive_events"])
                    covered = int(metrics["covered_site_traversals"])
                    if count != budget or covered != 3:
                        raise ValueError(f"Unexpected list or target count in fold {fold}, arm {arm}, K={budget}")
                    key = dict(fold=fold, arm=arm, run_id=run_id, budget=budget, tolerance_m=tolerance)
                    rows.append(dict(**key, matches=hits, referrals=count, covered_sites=covered,
                                     km=metrics["evaluated_distance_km"]))
                    for detail in details.loc[details.site_id.notna()].itertuples(index=False):
                        site_rows.append(dict(**key, site_id=int(detail.site_id),
                                              matched=int(detail.status == "true_positive")))
        print(f"Verified cohort and reference AP for fold {fold}", flush=True)

    per_list = pd.DataFrame(rows)
    summary = per_list.groupby(["arm", "budget", "tolerance_m"], as_index=False).agg(
        lists=("matches", "size"), matches=("matches", "sum"), referrals=("referrals", "sum"),
        covered_sites=("covered_sites", "sum"), km=("km", "sum"),
    )
    comparison = ["budget", "tolerance_m", "lists", "matches", "covered_sites", "referrals"]
    for arm, reference_arm in reference_arms.items():
        gold = gold_summary.query("arm == @reference_arm and passes == 1")[comparison].reset_index(drop=True)
        observed = summary.query("arm == @arm")[comparison].reset_index(drop=True)
        if len(gold) != len(BUDGETS) * len(TOLERANCES_M) or not gold.equals(observed):
            raise ValueError(f"Archived referral counts differ for {arm}")

    output.mkdir(parents=True)
    tables = dict(summary=summary, by_list=per_list, by_site=pd.DataFrame(site_rows), window_ap=pd.DataFrame(aps))
    for name, table in tables.items():
        write_csv(output / f"{name}.csv", table)
    write_json(output / "protocol.json", dict(
        purpose="Retrospective site-balanced loss proxy. No tuning and no external confirmation.",
        primary=dict(passes=1, budget=3, tolerance_m=5, eligible_sites=9, site_pass_opportunities=27),
        controls=dict(budgets=BUDGETS, tolerances_m=TOLERANCES_M, segment_m=SEGMENT_M, exclusion_m=20),
        objective=dict(unweighted="equal windows", class_balanced="equal total mass per class",
                       site_balanced="equal class mass and equal positive site mass",
                       model="standardized 66 features, logistic C=1, lbfgs, max_iter=2000"),
        inputs=inputs, sites_sha256=reference["sites_sha256"], features_sha256=feature_ready["features_sha256"],
        archive_protocol_sha256=file_hash(reference_path), archived_physics_protocol_sha256=file_hash(physics / "protocol.json"),
        runner_sha256=file_hash(Path(__file__)), outputs={path.name: file_hash(path) for path in sorted(output.glob("*.csv"))},
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=TRAINING / "artifacts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.artifacts, args.output)
