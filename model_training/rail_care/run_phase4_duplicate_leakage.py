"""Measure duplicate leakage under alternate partitioning and common clean-test support."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from recheck_dr_train_channel_eight import digest
from run_dr_train_canonical_numeric_qc import read_json, write_json
from run_phase3_label_free import date_split, feature_vector, fit_models, rank_agreement
from run_phase4_duplicate_verify import FULL_DIGEST, SOURCE, candidate_pairs

SEED = 9143
DRAWS = 500


def acquisition_components(keys, pairs):
    parent = {key[:4]: key[:4] for key in keys}

    def root(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    for a, b in pairs:
        parent[root(b[:4])] = root(a[:4])
    return {key: root(key[:4]) for key in keys}


def partition_simulation(keys, pairs, draw_count=DRAWS):
    implicated = {key for pair in pairs for key in pair}
    lookups = {
        "random_traversal": {key: key for key in keys},
        "calendar_date": {key: key[1] for key in keys},
        "vehicle_date_sequence_pair": {key: key[:4] for key in keys},
        "acquisition_and_decoded_component": acquisition_components(keys, pairs),
        "exclude_implicated": {key: key[:4] for key in keys if key not in implicated},
    }
    results = {}
    for policy, lookup in lookups.items():
        groups = {group: i for i, group in enumerate(sorted(set(lookup.values())))}
        ends = np.asarray([(groups[lookup[a]], groups[lookup[b]]) for a, b in pairs
                           if a in lookup and b in lookup], dtype=int).reshape(-1, 2)
        per_key = np.asarray([groups[g] for g in lookup.values()])
        rng = np.random.default_rng(SEED)
        crossed, share = [], []
        for _ in range(draw_count):
            sampled = rng.choice(len(groups), max(1, round(0.2 * len(groups))), replace=False)
            marked = np.zeros(len(groups), dtype=bool)
            marked[sampled] = True
            crossed.append(int(np.count_nonzero(marked[ends[:, 0]] ^ marked[ends[:, 1]])))
            share.append(float(marked[per_key].mean()))
        results[policy] = {"groups": len(groups), "eligible_traversals": len(lookup),
                           "duplicate_pairs_in_population": len(ends),
                           "cross_partition_pairs_mean": float(np.mean(crossed)),
                           "cross_partition_pairs_min_max": [min(crossed), max(crossed)],
                           "cross_partition_pairs_p05_p50_p95": np.quantile(crossed, [.05, .5, .95]).tolist(),
                           "test_share_mean": float(np.mean(share))}
    return results


def chronology_and_rankings(rows, pairs):
    entries = [(tuple(row["identity"]), feature_vector(row)) for row in rows
               if row["identity"][0] == "LRV4306"]
    entries = [(key, vector) for key, vector in entries if vector is not None]
    implicated = {key for pair in pairs for key in pair}
    keys, vectors = zip(*entries)
    x = np.asarray(vectors)
    days = np.array([datetime.strptime(key[1], "%Y%m%d").date() for key in keys])
    clean = np.array([key not in implicated for key in keys])
    before, future = date_split(days, clean)
    not_purged = (days <= max(days[before])) & ~clean
    raw_fit = before | not_purged
    late = days >= min(days[future])
    lookup = {k: i for i, k in enumerate(keys)}
    crossing = sum((raw_fit[lookup[a]] and late[lookup[b]]) or (raw_fit[lookup[b]] and late[lookup[a]])
                   for a, b in pairs)
    base, _ = fit_models(x[before])
    alternative, _ = fit_models(x[raw_fit])
    left, right = base(x[future]), alternative(x[future])
    ref_clean, ref_raw = base(x[before]), alternative(x[raw_fit])
    comparisons = {}
    for name, values in left.items():
        a = np.searchsorted(np.sort(ref_clean[name]), values, side="right") / before.sum()
        b = np.searchsorted(np.sort(ref_raw[name]), right[name], side="right") / raw_fit.sum()
        comparisons[name] = {**rank_agreement(values, right[name]),
                             "median_absolute_training_percentile_change": float(np.median(abs(a - b)))}
    return {"train_clean": int(before.sum()), "train_with_duplicates": int(raw_fit.sum()),
            "test_clean": int(future.sum()), "test_dates": len(set(days[future])),
            "pairs_crossing_uncontrolled_chronological_boundary": int(crossing),
            "rank_sensitivity_on_identical_clean_test": comparisons}


def run(root, output):
    start = perf_counter()
    if digest(root / "aggregate.json") != FULL_DIGEST:
        raise ValueError("Feature aggregate differs from pinned Phase III run")
    rows = [row for f in sorted(root.glob("features_*.json")) for row in read_json(f)["rows"]]
    keys = [tuple(row["identity"]) for row in rows]
    if len(keys) != 6240 or len(set(keys)) != len(keys):
        raise ValueError("Feature checkpoints incomplete or non-unique")
    pairs = candidate_pairs(rows)
    report = {"source_phase3_commit": SOURCE, "phase3_feature_aggregate_sha256": FULL_DIGEST,
              "script_sha256": digest(Path(__file__)), "numpy": np.__version__,
              "partition_draws": DRAWS, "seed": SEED,
              "partition_crossing": partition_simulation(keys, pairs),
              "chronological_sensitivity": chronology_and_rankings(rows, pairs),
              "scope": "Duplicate exposure and descriptive rank stability without supervised labels.",
              "wall_seconds": perf_counter() - start}
    write_json(output, report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.features, args.output)
