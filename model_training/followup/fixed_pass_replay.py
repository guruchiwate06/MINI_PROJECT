"""Compare common-route, fixed-workload inspections across one to three passes."""

from argparse import ArgumentParser
from itertools import combinations, product
from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import average_precision_score


CORE5_MODELS = ("rf", "cnn", "tcn", "ssl_tcn", "track_ot_multifold")
ABLATION_MODELS = (
    "track_ot_vibration",
    "track_ot_generic_ot",
    "track_ot_no_drift",
    "track_ot_no_cross_run",
)
ALL9_MODELS = CORE5_MODELS + ABLATION_MODELS


def _resolve_run_path(artifacts: Path, model: str, fold: int, seed: int) -> Path:
    if model in ("rf", "cnn", "tcn", "ssl_tcn"):
        return artifacts / "experiments" / f"fold{fold}_{model}_s{seed}"
    if model == "track_ot_multifold":
        return artifacts / "track_ot_multifold" / f"track_ot_pp_fold{fold}_full_s{seed}"
    if model.startswith("track_ot_"):
        variant = model.replace("track_ot_", "", 1)
        if fold == 1 and seed == 42:
            return artifacts / "track_ot" / f"track_ot_pp_fold1_{variant}_s42"
        return artifacts / "track_ot_ablations_multifold" / f"track_ot_pp_fold{fold}_{variant}_s{seed}"
    raise ValueError(f"Unknown model identifier: {model}")


def _site_stratum(site_type: str) -> str:
    if site_type == "Joints":
        return "Joints"
    if site_type in ("Divergence", "Convergence"):
        return "Turnouts"
    raise ValueError(f"Unexpected site type: {site_type}")


def run(source: Path, artifacts: Path, output: Path, models_suite: str = "core5", budgets=(1, 2, 3)):
    sys.path.insert(0, str(source.resolve()))
    from railvivid.common import file_hash, read_json, write_csv, write_json
    from railvivid.events import EVENT_PROTOCOL, EventScorer
    from railvivid.metrics import classification_metrics
    from railvivid.repeated import segment_table
    from railvivid.replay import (
        COHORT_COLUMNS,
        FOLDS,
        SEEDS,
        WINDOW_METRICS,
        assert_same_observations,
        read_predictions,
        verify_text_artifact,
    )
    from railvivid.spatial_consensus import REFERRAL_EXCLUSION_M, fixed_referrals, score_passes

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    models = CORE5_MODELS if models_suite == "core5" else ALL9_MODELS
    budgets = tuple(int(b) for b in budgets)

    prepared = artifacts / "railvivid_v1"
    sites_path = prepared / "sites.csv"
    verify_text_artifact(sites_path, read_json(prepared / "READY.json")["artifacts"]["sites.csv"])
    sites = pd.read_csv(sites_path)
    sites["stratum"] = sites["type"].map(_site_stratum)
    site_meta = sites.set_index("id")[["type", "stratum", "chainage_m"]]

    inputs, cohort_refs, rows, events = [], {}, [], []
    for fold, model, seed in product(FOLDS, models, SEEDS):
        src = _resolve_run_path(artifacts, model, fold, seed)
        ev = src / "evaluations" / "test_clean"
        ready = read_json(ev / "READY.json")["artifacts"]
        for name in ("predictions.csv", "provenance.json", "metrics.json"):
            verify_text_artifact(ev / name, ready[name])
        identity = read_json(ev / "provenance.json")
        digest = identity["split_fingerprint"]
        if fold not in cohort_refs:
            folder = prepared / "splits" / digest[:20]
            manifest_path = folder / "manifest.csv"
            verify_text_artifact(manifest_path, read_json(folder / "READY.json")["manifest_sha256"])
            manifest = pd.read_csv(manifest_path).sort_values("window_id")
            cohort_refs[fold] = ((digest, identity["cohort_fingerprint"]), manifest)
        expected_identity, manifest = cohort_refs[fold]
        if expected_identity != (digest, identity["cohort_fingerprint"]):
            raise ValueError(f"Published split/cohort identity changed for fold {fold}: {src}")

        val_file = src / "validation_predictions.csv"
        test_file = ev / "predictions.csv"
        parts = {
            "validation": read_predictions(val_file, "validation"),
            "test": read_predictions(test_file, "test"),
        }
        for part_name, frame in parts.items():
            expected = manifest.loc[manifest.partition.eq(part_name), COHORT_COLUMNS].reset_index(drop=True)
            assert_same_observations(expected, frame, f"{model} fold {fold} seed {seed} {part_name}")
        if set(parts["validation"].run_id) & set(parts["test"].run_id):
            raise ValueError(f"Validation and test traversals overlap: {src}")

        orig_m = read_json(ev / "metrics.json")
        chk = classification_metrics(parts["test"].label, parts["test"].probability, orig_m["threshold"])
        if any(abs(chk[k] - orig_m[k]) > 1e-12 for k in WINDOW_METRICS):
            raise ValueError(f"Published window metrics failed verification: {src}")

        inputs.append({
            "path": src.relative_to(artifacts).as_posix(),
            "fold": fold,
            "model": model,
            "seed": seed,
            "split_fingerprint": digest,
            "cohort_fingerprint": identity["cohort_fingerprint"],
            "validation_sha256": file_hash(val_file),
            "test_published_sha256": ready["predictions.csv"],
            "metrics_published_sha256": ready["metrics.json"],
        })

        test = segment_table(parts["test"], sites, 5.0, 6.0, 18.0)
        pass_ids = sorted(test.run_id.unique())
        if len(pass_ids) != 3:
            raise ValueError("Exactly three held-out runs are required")
        for count in (1, 2, 3):
            for subset in combinations(pass_ids, count):
                scores = score_passes(test, subset, "mean")
                known = scores.label.isin([0, 1])
                ap = average_precision_score(scores.loc[known, "label"], scores.loc[known, "probability"])
                for budget, tolerance in product(budgets, (5.0, 10.0)):
                    referrals = fixed_referrals(scores, budget)
                    metrics, locations = EventScorer(referrals, sites, tolerance_m=tolerance).score(1.0, details=True)
                    hits = metrics["true_positive_events"]
                    if hits + metrics["false_positive_events"] != budget:
                        raise ValueError("The common route cannot accommodate the full inspection list")
                    if metrics["covered_site_traversals"] != 3:
                        raise ValueError("Common-route support lost one of the three held-out sites")
                    site_hits = locations.loc[locations.site_id.notna()].copy()
                    site_hits["site_id_int"] = site_hits["site_id"].astype(int)
                    site_hits["stratum"] = site_hits["site_id_int"].map(site_meta["stratum"])
                    joint_hits = int((site_hits["stratum"].eq("Joints") & site_hits["status"].eq("true_positive")).sum())
                    turnout_hits = int((site_hits["stratum"].eq("Turnouts") & site_hits["status"].eq("true_positive")).sum())
                    key = dict(
                        fold=fold,
                        model=model,
                        seed=seed,
                        passes=count,
                        test_runs="|".join(subset),
                        budget=budget,
                        tolerance_m=tolerance,
                    )
                    rows.append({
                        **key,
                        "segment_ap": ap,
                        "matches": hits,
                        "joint_matches": joint_hits,
                        "turnout_matches": turnout_hits,
                        "route_km": metrics["evaluated_distance_km"],
                    })
                    events.append(locations.assign(**key))

    subsets = pd.DataFrame(rows)
    locations = pd.concat(events, ignore_index=True)
    expected_rows = len(models) * len(FOLDS) * len(SEEDS) * 7 * len(budgets) * 2
    if len(subsets) != expected_rows:
        raise ValueError(f"Incomplete pass-by-budget evaluation: {len(subsets)} != {expected_rows}")
    if not subsets.groupby("fold").route_km.nunique().eq(1).all():
        raise ValueError("Route support differs between pass counts or detectors")

    keys = ["fold", "model", "seed", "passes", "budget", "tolerance_m"]
    fits = subsets.groupby(keys, as_index=False)[["segment_ap", "matches", "joint_matches", "turnout_matches", "route_km"]].mean()
    summary = fits.groupby(keys[1:2] + keys[3:], as_index=False)[["segment_ap", "matches", "joint_matches", "turnout_matches"]].mean()

    covered = locations.loc[locations.site_id.notna()].copy()
    covered["site_id"] = covered["site_id"].astype(int)
    covered["site_type"] = covered["site_id"].map(site_meta["type"])
    covered["stratum"] = covered["site_id"].map(site_meta["stratum"])
    covered["matched"] = covered["status"].eq("true_positive").astype(int)

    by_site_seed = (
        covered.groupby(
            ["fold", "seed", "site_id", "site_type", "stratum", "model", "passes", "budget", "tolerance_m"],
            as_index=False,
        )["matched"]
        .agg(matched_subsets="sum", subset_traversals="size")
    )
    by_site_seed["match_rate"] = by_site_seed["matched_subsets"] / by_site_seed["subset_traversals"]

    by_site = (
        by_site_seed.groupby(
            ["fold", "site_id", "site_type", "stratum", "model", "passes", "budget", "tolerance_m"],
            as_index=False,
        )
        .agg(
            sum=("matched_subsets", "sum"),
            size=("subset_traversals", "sum"),
            n_seeds=("seed", "nunique"),
            seeds_with_any_match=("matched_subsets", lambda s: int((s > 0).sum())),
            mean_match_rate=("match_rate", "mean"),
        )
    )

    by_fold_seed_stratum = (
        covered.groupby(
            ["fold", "seed", "stratum", "model", "passes", "budget", "tolerance_m"],
            as_index=False,
        )
        .agg(
            physical_sites_in_fold=("site_id", "nunique"),
            subset_traversals=("matched", "size"),
            matched_count=("matched", "sum"),
            total_subsets=("test_runs", "nunique"),
        )
    )
    by_fold_seed_stratum["mean_matches_per_subset"] = (
        by_fold_seed_stratum["matched_count"] / by_fold_seed_stratum["total_subsets"]
    )
    by_fold_seed_stratum["stratum_recovery_rate"] = (
        by_fold_seed_stratum["matched_count"] / by_fold_seed_stratum["subset_traversals"]
    )

    by_fold_stratum = (
        by_fold_seed_stratum.groupby(
            ["fold", "stratum", "model", "passes", "budget", "tolerance_m"],
            as_index=False,
        )
        .agg(
            physical_sites_in_fold=("physical_sites_in_fold", "first"),
            n_seeds=("seed", "nunique"),
            total_subsets=("total_subsets", "sum"),
            subset_traversals=("subset_traversals", "sum"),
            matched_count=("matched_count", "sum"),
            mean_matches_per_subset=("mean_matches_per_subset", "mean"),
            stratum_recovery_rate=("stratum_recovery_rate", "mean"),
        )
    )

    site_counts = (
        covered.groupby("stratum")
        .agg(n_physical_sites=("site_id", "nunique"), folds_represented=("fold", lambda s: ",".join(map(str, sorted(s.unique())))))
    )
    stratum_summary = (
        covered.groupby(["stratum", "model", "passes", "budget", "tolerance_m"], as_index=False)
        .agg(
            n_fits=("seed", lambda _: 0),  # overwritten cleanly below
            site_subset_traversals=("matched", "size"),
            matched_count=("matched", "sum"),
            site_equal_recovery_rate=("matched", "mean"),
        )
    )
    fit_subset_stats = (
        by_fold_seed_stratum.groupby(["stratum", "model", "passes", "budget", "tolerance_m"], as_index=False)
        .agg(
            n_fits=("seed", "size"),
            mean_matches_per_fit_subset=("mean_matches_per_subset", "mean"),
            mean_fold_seed_recovery_rate=("stratum_recovery_rate", "mean"),
        )
    )
    stratum_summary = stratum_summary.drop(columns=["n_fits"]).merge(
        fit_subset_stats, on=["stratum", "model", "passes", "budget", "tolerance_m"], validate="one_to_one"
    )
    stratum_summary["n_physical_sites"] = stratum_summary["stratum"].map(site_counts["n_physical_sites"])
    stratum_summary["folds_represented"] = stratum_summary["stratum"].map(site_counts["folds_represented"])
    stratum_summary = stratum_summary[
        [
            "stratum", "model", "passes", "budget", "tolerance_m",
            "n_physical_sites", "folds_represented", "n_fits",
            "site_subset_traversals", "matched_count",
            "site_equal_recovery_rate", "mean_matches_per_fit_subset", "mean_fold_seed_recovery_rate",
        ]
    ]

    output.mkdir(parents=True)
    tables = (
        ("subsets", subsets),
        ("referrals", locations),
        ("per_fit", fits),
        ("summary", summary),
        ("by_site", by_site),
        ("by_site_seed", by_site_seed),
        ("by_fold_seed_stratum", by_fold_seed_stratum),
        ("by_fold_stratum", by_fold_stratum),
        ("stratum_summary", stratum_summary),
    )
    for name, table in tables:
        write_csv(output / f"{name}.csv", table)

    write_json(output / "protocol.json", {
        "scorer": EVENT_PROTOCOL,
        "models_suite": models_suite,
        "models": list(models),
        "route_segment_m": 5.0,
        "budgets": list(budgets),
        "match_tolerances_m": [5.0, 10.0],
        "referral_exclusion_m": REFERRAL_EXCLUSION_M,
        "strata_mapping": {
            "Joints": sorted(int(i) for i in sites.loc[sites.stratum.eq("Joints"), "id"]),
            "Turnouts": sorted(int(i) for i in sites.loc[sites.stratum.eq("Turnouts"), "id"]),
        },
        "sites_sha256": file_hash(sites_path),
        "prediction_inputs": inputs,
        "output_sha256": {p.name: file_hash(p) for p in sorted(output.glob("*.csv"))},
        "pass_aggregation": "Mean score per pass per 5 m segment, then equal mean over each selected subset; whole route eligible for referrals.",
        "interpretation": "Descriptive replay on fixed spatial folds. Equal subset means per fit; repeats and seeds reuse the same physical sites (7 Joints across Folds 1-3, 2 Turnouts in Fold 2 only) and must not be treated as independent sites.",
    })
    print(f"Verified {len(subsets)} subset/budget/tolerance outcomes across {len(models)} models and {len(by_site)} site summaries")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models-suite", choices=("core5", "all9"), default="core5")
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    run(args.scorer, args.artifacts, args.output, models_suite=args.models_suite, budgets=args.budgets)
