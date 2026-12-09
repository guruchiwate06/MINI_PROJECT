"""Archived-score study of fixed-budget, label-blind spatial referral policies."""

from argparse import ArgumentParser
from itertools import combinations, product
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter_ns

from referral_selection import (
    FeasibleSubsets, exact_additive, greedy, marginal_coverage, ordered_match, uniform_spatial,
)
from run_spatial_benchmark import (
    BUDGETS, ORIGINS, TOLERANCES, FOLLOWUP, FULL, REFERENCE, TRAINING, EventScorer, adaptive_scores,
    file_hash, load_fit, np, pd, process_scores, quality_from_predictions, read_json, replay,
    score_passes, segment_table, validation_weight, write_csv, write_json,
)
from railvivid.events import coverage_intervals
from railvivid.spatial_consensus import fixed_referrals

SEPARATION = 20.0
COVERAGE_RADIUS = 15.0
RANDOM_SEED = 294017
# Primary pool, followed by one-factor retrospective sensitivities.
DESIGN = ((5.0, 0.0, SEPARATION, (1, 2, 3), BUDGETS, TOLERANCES),
          *((5.0, origin, SEPARATION, (1,), (3,), (5.0,)) for origin in ORIGINS[1:]),
          *((5.0, 0.0, d, (1,), (3,), (5.0,)) for d in (10.0, 30.0)),
          (10.0, 0.0, SEPARATION, (1,), (3,), (5.0,)))


def target_positions(scores, sites):
    supports = coverage_intervals(scores)
    return tuple(float(x) for x in sites.chainage_m if any(a <= x <= b for a, b in supports))


def record_baselines(scores, sites, context, budgets, tolerances, draws):
    x = tuple(scores.chainage_m)
    widths = tuple(scores.support_max_m - scores.support_min_m)
    targets = target_positions(scores, sites)
    distance_km = sum(widths) / 1000.0
    for budget in budgets:
        feasible = FeasibleSubsets(x, budget, context["separation_m"])
        uniform = tuple(x[i] for i in uniform_spatial(x, widths, budget, context["separation_m"],
                                                      feasible.cardinality))
        samples = [tuple(x[i] for i in draw) for draw in feasible.draw(draws, RANDOM_SEED + context["fold"])]
        for tolerance in tolerances:
            uniform_hits, uniform_error = ordered_match(uniform, targets, tolerance)
            random_hits = [ordered_match(draw, targets, tolerance)[0] for draw in samples]
            yield dict(
                **context, budget=budget, tolerance_m=tolerance, covered_sites=len(targets),
                route_km=distance_km, feasible_referrals=feasible.cardinality,
                feasible_sets=str(feasible.counts[feasible.cardinality][0]), random_draws=draws,
                uniform_matches=uniform_hits, uniform_total_error_m=uniform_error,
                random_mean_matches=mean(random_hits), random_mcse_matches=stdev(random_hits) / sqrt(draws),
            )


def record_decisions(scores, sites, context, budgets, tolerances):
    x = tuple(float(v) for v in scores.chainage_m)
    q = tuple(float(v) for v in scores.probability)
    lower = scores.support_min_m.to_numpy()
    upper = scores.support_max_m.to_numpy()
    components = tuple(np.r_[0, np.cumsum(lower[1:] > upper[:-1] + 1e-6)])
    separation = context["separation_m"]
    targets = target_positions(scores, sites)
    arms = [
        ("greedy", lambda b: greedy(x, q, b, separation)),
        ("exact_additive", lambda b: exact_additive(x, q, b, separation)),
        ("coverage_greedy", lambda b: marginal_coverage(x, q, components, b, separation, COVERAGE_RADIUS)),
    ]
    for budget in budgets:
        selections = {}
        for policy, choose in arms:
            stamp = perf_counter_ns()
            indices = choose(budget)
            runtime_ns = perf_counter_ns() - stamp
            if any(x[j] - x[i] <= separation for i, j in zip(indices, indices[1:])):
                raise ValueError("Selection violated referral separation")
            selections[policy] = indices, sum(q[i] for i in indices), runtime_ns
        added = selections["exact_additive"]
        historical = selections["greedy"]
        if len(added[0]) == len(historical[0]) and added[1] + 1e-12 < historical[1]:
            raise ValueError("Exact score objective underperformed a feasible greedy set")
        if separation == SEPARATION:
            old = tuple(np.flatnonzero(fixed_referrals(scores, budget).probability.to_numpy() == 1))
            if old != historical[0]:
                raise ValueError("Greedy selector did not match the historical implementation")
        for policy, (chosen, total, elapsed) in selections.items():
            binary = np.zeros(len(x), dtype=float)
            binary[list(chosen)] = 1.0
            flagged = scores.assign(probability=binary)
            for tolerance in tolerances:
                metrics, locations = EventScorer(flagged, sites, tolerance_m=tolerance).score(1.0, details=True)
                hits = int(metrics["true_positive_events"])
                refs = hits + int(metrics["false_positive_events"])
                verified_hits, verified_error = ordered_match(tuple(x[i] for i in chosen), targets, tolerance)
                error = sum(locations.loc[locations.status.eq("true_positive"), "error_m"])
                if (refs != len(chosen) or verified_hits != hits or len(targets) != metrics["covered_site_traversals"]
                        or not isclose(verified_error, error, abs_tol=1e-9)):
                    raise ValueError("Independent ordered matching disagrees with historical verification")
                entry = dict(**context, policy=policy, budget=budget, tolerance_m=tolerance, matches=hits,
                             referrals=refs, covered_sites=len(targets), route_km=metrics["evaluated_distance_km"],
                             localization_total_error_m=error, candidate_count=len(x), selection_time_ns=elapsed,
                             additive_score=total,
                             additive_gap=added[1] - total if len(chosen) == len(added[0]) else None)
                yield entry, locations.loc[locations.site_id.notna()]


def verify_history(outcomes):
    main = outcomes.loc[
        outcomes.segment_m.eq(5) & outcomes.origin_m.eq(0) & outcomes.separation_m.eq(20)
        & outcomes.budget.eq(3) & outcomes.policy.eq("greedy")
    ]
    expected = dict(rf=28, rf_tcn=36, rf_tcn_local=42, rf_tcn_moving_average=41,
                    track_ot_full=10, rf_track_ot_equal=23, rail_care=28)
    for model, hits in expected.items():
        rows = main.loc[main.model.eq(model) & main.passes.eq(1) & main.tolerance_m.eq(5)]
        if len(rows) != 27 or rows.matches.sum() != hits or rows.covered_sites.sum() != 81 or rows.referrals.sum() != 81:
            raise ValueError(f"Historical primary comparison failed for {model}")
    rows = main.loc[main.model.eq("rf_track_ot_equal") & main.passes.eq(3) & main.tolerance_m.eq(10)]
    if len(rows) != 9 or rows.matches.sum() != 19 or rows.covered_sites.sum() != 27 or rows.referrals.sum() != 27:
        raise ValueError("Historical three-pass equal-fusion comparison failed")


def run(artifacts, output, draws):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if draws < 1000:
        raise ValueError("The protocol fixes a minimum of 1,000 random draws")
    reference = read_json(FOLLOWUP / "fixed_referral_complementarity_evidence" / "protocol.json")
    pinned = {(p["fold"], p["seed"], p["model"]): p for p in reference["prediction_inputs"]}
    sites_path = artifacts / "railvivid_v1" / "sites.csv"
    replay.verify_text_artifact(sites_path, reference["sites_sha256"])
    sites = pd.read_csv(sites_path)
    refs, inputs, rows, by_site, baselines = {}, [], [], [], []
    for fold, seed in product(replay.FOLDS, replay.SEEDS):
        fitted = {model: load_fit(artifacts, pinned, refs, fold, seed, model) for model in ("rf", "tcn", FULL)}
        inputs.extend(pinned[fold, seed, model] for model in fitted)
        rf_val, rf_test = fitted["rf"]
        tcn_val, tcn_test = fitted["tcn"]
        _, full_test = fitted[FULL]
        rf = rf_test.probability.to_numpy()
        full = full_test.probability.to_numpy()
        weight = validation_weight(rf_val, tcn_val)
        fusion = weight * rf + (1.0 - weight) * tcn_test.probability.to_numpy()
        arms = dict(
            rf=(rf, "mean"), rf_tcn=(fusion, "mean"), rf_tcn_local=(fusion, "local_mean"),
            rf_tcn_moving_average=(fusion, "moving_average"), track_ot_full=(full, "mean"),
            rf_track_ot_equal=((rf + full) / 2.0, "mean"),
            rail_care=(adaptive_scores(rf, full, quality_from_predictions(full_test)), "mean"),
        )
        geometry_by_grid = {}
        for segment_m, origin, separation, pass_counts, budgets, tolerances in DESIGN:
            common = dict(fold=fold, segment_m=segment_m, origin_m=origin, separation_m=separation)
            for model, (probabilities, method) in arms.items():
                segments = segment_table(rf_test.assign(probability=probabilities), sites, segment_m, 6.0, 18.0,
                                         origin_m=origin)
                run_keys = sorted(segments.run_id.unique())
                if len(run_keys) != 3:
                    raise ValueError("The frozen fold does not contain exactly three held-out traversals")
                fields = ["run_id", "segment", "support_min_m", "support_max_m"]
                geometry = segments[fields]
                standard = geometry_by_grid.setdefault((segment_m, origin), geometry)
                if not geometry.equals(standard):
                    raise ValueError("Identical-support comparison failed")
                if model == "rf" and seed == replay.SEEDS[0]:
                    example = score_passes(segments, [run_keys[0]], "mean")
                    baselines.extend(record_baselines(example, sites, common, budgets, tolerances, draws))
                aggregation = "local_mean" if method == "local_mean" else "mean"
                for count in pass_counts:
                    for selected in combinations(run_keys, count):
                        scores = process_scores(score_passes(segments, list(selected), aggregation), method)
                        context = dict(**common, seed=seed, model=model, passes=count, pass_subset="|".join(selected))
                        for row, locations in record_decisions(scores, sites, context, budgets, tolerances):
                            rows.append(row)
                            for location in locations.itertuples(index=False):
                                by_site.append(dict(**context, policy=row["policy"], budget=row["budget"],
                                                    tolerance_m=row["tolerance_m"], site_id=int(location.site_id),
                                                    matched=int(location.status == "true_positive")))
        print(f"Verified fold {fold}, seed {seed}", flush=True)
    outcomes = pd.DataFrame(rows)
    verify_history(outcomes)
    dimensions = ["segment_m", "origin_m", "separation_m", "model", "policy", "passes", "budget", "tolerance_m"]
    summary = outcomes.groupby(dimensions, as_index=False).agg(
        lists=("matches", "size"), matches=("matches", "sum"), referrals=("referrals", "sum"),
        covered_sites=("covered_sites", "sum"), mean_additive_score=("additive_score", "mean"),
        mean_equal_cardinality_gap=("additive_gap", "mean"), equal_cardinality_lists=("additive_gap", "count"),
        mean_route_km=("route_km", "mean"), median_selection_time_ns=("selection_time_ns", "median"),
    )
    zero_budget = pd.DataFrame(baselines)
    site_summary = pd.DataFrame(by_site).groupby(dimensions + ["fold", "site_id"], as_index=False).agg(
        observations=("matched", "size"), matches=("matched", "sum"),
    )
    output.mkdir(parents=True)
    for name, table in dict(summary=summary, per_list=outcomes, by_site=site_summary,
                            spatial_baselines=zero_budget).items():
        write_csv(output / f"{name}.csv", table)
    write_json(output / "protocol.json", dict(
        archive=REFERENCE, inputs=inputs, scorer="bounded-chainage-v1 cross-checked by ordered dynamic programming",
        archive_reuse="Retrospective common route mask uses the full held-out pass pool. Scores use only selected passes.",
        selector_inputs="Only segment coordinates, predicted scores and support components. No site labels.",
        primary=dict(segment_m=5, origin_m=0, separation_m=20, passes=1, budget=3, tolerance_m=5),
        staged_factorial=DESIGN, random_seed=RANDOM_SEED, random_draws_per_geometry=draws,
        coverage_radius_m=COVERAGE_RADIUS,
        runner_sha256=file_hash(Path(__file__)), selector_sha256=file_hash(Path(__file__).with_name("referral_selection.py")),
        outputs={path.name: file_hash(path) for path in sorted(output.glob("*.csv"))},
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=TRAINING / "artifacts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-draws", type=int, default=1000)
    args = parser.parse_args()
    run(args.artifacts, args.output, args.random_draws)
