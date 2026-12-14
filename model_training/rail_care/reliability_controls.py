"""Score-only controls for the value of the RAIL-CARE reliability signal."""

import numpy as np


BLOCK_M = 20.0
PERMUTATION_SEEDS = tuple(range(1201, 1221))


def permute_quality(quality, run_ids, chainage, seed):
    """Swap same-size blocks of available weights within each traversal."""
    permuted = quality.copy()
    generator = np.random.default_rng(seed)
    for run in np.unique(run_ids):
        eligible = np.flatnonzero((run_ids == run) & (quality > 0))
        eligible = eligible[np.argsort(chainage[eligible], kind="stable")]
        boundaries = np.floor(chainage[eligible] / BLOCK_M).astype(int)
        length_groups = {}
        for block in np.unique(boundaries):
            indices = eligible[boundaries == block]
            length_groups.setdefault(len(indices), []).append(indices)
        for matching in length_groups.values():
            for destination, source in enumerate(generator.permutation(len(matching))):
                permuted[matching[destination]] = quality[matching[source]]
    return permuted


def score_controls(rf, auxiliary, development_quality, quality, run_ids, chainage):
    """Use development quality for the frozen control and labels in none of these arms."""
    development_mean = float(development_quality.mean() / 2)
    test_mean = float(quality.mean() / 2)
    eligible = quality > 0
    available_mean = float(quality[eligible].mean() / 2) if eligible.any() else 0.0
    difference = auxiliary - rf
    arms = {
        "constant_dev_mean": rf + development_mean * difference,
        "constant_test_mean_diagnostic": rf + test_mean * difference,
        "constant_test_available_diagnostic": rf + available_mean * eligible * difference,
    }
    movement = []
    for seed in PERMUTATION_SEEDS:
        permuted = permute_quality(quality, run_ids, chainage, seed)
        arms[f"block_permuted_{seed}"] = rf + (permuted / 2) * difference
        movement.append(dict(permutation_seed=seed, moved_windows=int(np.count_nonzero(permuted != quality))))
    calibration = dict(development_auxiliary_weight=development_mean, test_auxiliary_weight=test_mean,
                       test_available_auxiliary_weight=available_mean, test_windows=len(quality),
                       test_available_windows=int(eligible.sum()))
    return arms, calibration, movement
