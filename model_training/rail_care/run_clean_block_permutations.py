"""Extend the clean RAIL-CARE block-shuffle diagnostic using frozen predictions."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from referral_selection import greedy, ordered_match
from reliability_controls import BLOCK_M, PERMUTATION_SEEDS, permute_quality
from run_referral_optimization import target_positions
from run_spatial_benchmark import (
    FOLLOWUP, FULL, TRAINING, file_hash, load_fit, np, pd, quality_from_predictions,
    read_json, replay, segment_table, write_csv, write_json,
)


SEEDS = tuple(range(1201, 2201))
BUDGET = 3
TOLERANCE_M = 5.0
SEPARATION_M = 20.0
SEGMENT_M = 5.0


def list_geometries(frame, sites):
    segments = segment_table(frame, sites, SEGMENT_M, 6.0, 18.0, origin_m=0)
    segment_ids = (frame.chainage_m.to_numpy() // SEGMENT_M).astype(int)
    runs = frame.run_id.to_numpy()
    result = []
    for name, subset in segments.groupby("run_id"):
        subset = subset.sort_values("segment").reset_index(drop=True)
        mapped = subset.segment.to_numpy()
        rows = np.flatnonzero((runs == name) & np.isin(segment_ids, mapped))
        ids = np.searchsorted(mapped, segment_ids[rows])
        counts = np.bincount(ids, minlength=len(subset))
        centres = tuple(subset.chainage_m)
        targets = target_positions(subset, sites)
        if len(targets) != 3 or np.any(counts == 0):
            raise ValueError("Run support differs from the primary archive")
        result.append((rows, ids, counts, centres, targets))
    if len(result) != 3:
        raise ValueError("Expected three matched one-pass geometries")
    return result


def recovery(probabilities, geometries):
    hits = 0
    for rows, ids, counts, centres, targets in geometries:
        q = np.bincount(ids, weights=probabilities[rows], minlength=len(centres)) / counts
        chosen = greedy(centres, q, BUDGET, SEPARATION_M)
        if len(chosen) != BUDGET:
            raise ValueError("A primary list did not fill its budget")
        hits += ordered_match(tuple(centres[i] for i in chosen), targets, TOLERANCE_M)[0]
    return hits


def run(artifacts, old_controls, output):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    old_draws_file = old_controls / "permutation_outcomes.csv"
    old_protocol = read_json(old_controls / "protocol.json")
    replay.verify_text_artifact(old_draws_file, old_protocol["outputs"]["permutation_outcomes.csv"])
    history = pd.read_csv(old_draws_file)
    history = history.loc[history.scenario.eq("clean")].set_index("permutation_seed")
    if set(history.index) != set(PERMUTATION_SEEDS) or not set(PERMUTATION_SEEDS).issubset(SEEDS):
        raise ValueError("Expected the original twenty seeds as a prefix")

    pinned = read_json(FOLLOWUP / "fixed_referral_complementarity_evidence" / "protocol.json")
    expected = {(i["fold"], i["seed"], i["model"]): i for i in pinned["prediction_inputs"]}
    sites_file = artifacts / "railvivid_v1" / "sites.csv"
    replay.verify_text_artifact(sites_file, pinned["sites_sha256"])
    sites = pd.read_csv(sites_file)
    refs, inputs = {}, []
    adaptive, available = 0, 0
    hits = {s: 0 for s in SEEDS}
    movement = {s: 0 for s in SEEDS}
    for fold, seed in product(replay.FOLDS, replay.SEEDS):
        _, rf = load_fit(artifacts, expected, refs, fold, seed, "rf")
        _, full = load_fit(artifacts, expected, refs, fold, seed, FULL)
        inputs.extend(expected[fold, seed, model] for model in ("rf", FULL))
        quality = quality_from_predictions(full)
        run_ids = rf.run_id.to_numpy()
        distance = rf.chainage_m.to_numpy()
        p_rf = rf.probability.to_numpy()
        effect = (full.probability.to_numpy() - p_rf) / 2
        geometry = list_geometries(rf, sites)
        adaptive += recovery(p_rf + quality * effect, geometry)
        available += int(np.count_nonzero(quality))
        for draw in SEEDS:
            shuffled = permute_quality(quality, run_ids, distance, draw)
            hits[draw] += recovery(p_rf + shuffled * effect, geometry)
            movement[draw] += int(np.count_nonzero(shuffled != quality))
        print(f"Verified fold {fold}, model seed {seed}", flush=True)

    for seed, row in history.iterrows():
        if (hits[seed], movement[seed], adaptive, available) != (
            row.matches, row.moved_windows, row.adaptive_matches, row.available_windows
        ):
            raise ValueError(f"Historical block-shuffle parity failed for seed {seed}")
    values = list(hits.values())
    output.mkdir(parents=True)
    draws_file = output / "clean_draws.csv"
    write_csv(draws_file, pd.DataFrame([
        dict(permutation_seed=seed, matches=hits[seed], moved_windows=movement[seed]) for seed in SEEDS
    ]))
    write_json(output / "protocol.json", dict(
        artifact_inputs=inputs, historical_sha256=file_hash(old_draws_file), history_checked=len(history),
        runner_sha256=file_hash(Path(__file__)), block_m=BLOCK_M, segment_m=SEGMENT_M,
        budget=BUDGET, tolerance_m=TOLERANCE_M, separation_m=SEPARATION_M,
        pass_count=1, scenario="clean", opportunities=81, physical_sites=9,
        adaptive_matches=adaptive, available_windows=available, draws=len(values), first_seed=SEEDS[0],
        last_seed=SEEDS[-1], mean_matches=mean(values), minimum=min(values), maximum=max(values),
        monte_carlo_mean_se=stdev(values)/(len(values)**0.5),
        below_adaptive=sum(h < adaptive for h in values), tied_adaptive=values.count(adaptive),
        above_adaptive=sum(h > adaptive for h in values),
        outputs={draws_file.name: file_hash(draws_file)},
        interpretation="Conditional within-traversal shuffle. Exchangeability has not been established.",
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=TRAINING / "artifacts")
    parser.add_argument("--old-controls", type=Path, default=TRAINING / "rail_care" / "evidence" / "v01_controls")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.artifacts, args.old_controls, args.output)
