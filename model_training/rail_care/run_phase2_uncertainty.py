"""Exhaustively compare referral rules under frozen, synthetic location errors."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
import csv
import hashlib
import json

from referral_selection import FeasibleSubsets, exact_additive, greedy, uniform_spatial

POSITIONS = tuple(range(0, 201, 10))
BUDGET = 3
SEPARATION = 20
TOLERANCE = 8
SEEDS = tuple(range(60))
LAYOUTS = {"spread": (40, 100, 160), "clustered": (72, 94, 116)}
TRAINING_SHIFTS = (-12, 0, 12)
EVALUATION_SHIFTS = {"nominal": (0,), "within_model": (-12, 0, 12), "out_of_model": (-24, 24)}


def match_count(referrals, targets):
    """Maximum cardinality for sorted positions and equal matching radii."""
    hits = 0
    j = 0
    for referral in referrals:
        while j < len(targets) and targets[j] < referral - TOLERANCE:
            j += 1
        if j < len(targets) and targets[j] <= referral + TOLERANCE:
            hits += 1
            j += 1
    return hits


def scenarios(nominal, shifts, jitter):
    return [tuple(sorted(site + shift + error for site, error in zip(nominal, row, strict=True)))
            for shift in shifts for row in jitter]


def writerows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output):
    feasible = FeasibleSubsets(POSITIONS, BUDGET, SEPARATION)
    if feasible.cardinality != BUDGET:
        raise ValueError("The synthetic pool cannot fill the fixed referral budget")
    subsets = tuple(feasible.unrank(rank) for rank in range(feasible.counts[BUDGET][0]))
    uniform = uniform_spatial(POSITIONS, (10,) * len(POSITIONS), BUDGET, SEPARATION, BUDGET)
    rows, grouped = [], defaultdict(list)
    for (layout, means), seed in product(LAYOUTS.items(), SEEDS):
        random = Random(seed)
        nominal = tuple(site + random.randint(-4, 4) for site in means)
        noise = tuple(random.random() * 0.30 for _ in POSITIONS)
        scores = tuple(sum(1 / (1 + ((x - site) / 12) ** 2) for site in nominal) + noise[index]
                       for index, x in enumerate(POSITIONS))
        fit_jitter = tuple(tuple(random.randint(-4, 4) for _ in nominal) for _ in range(5))
        eval_jitter = tuple(tuple(random.randint(-6, 6) for _ in nominal) for _ in range(25))
        train = [scenarios(nominal, (shift,), fit_jitter) for shift in TRAINING_SHIFTS]
        lists = {
            "uniform": uniform, "greedy_additive": greedy(POSITIONS, scores, BUDGET, SEPARATION),
            "exact_additive": exact_additive(POSITIONS, scores, BUDGET, SEPARATION),
        }
        # Coverage arms get explicit uncertain target hypotheses, an information advantage.
        expected, robust = None, None
        for subset in subsets:
            referrals = tuple(POSITIONS[index] for index in subset)
            counts = [sum(match_count(referrals, world) for world in group) for group in train]
            expected_score = (sum(counts),)
            robust_score = (min(counts), sum(counts))
            if expected is None or expected_score > expected[0]:
                expected = expected_score, subset
            if robust is None or robust_score > robust[0]:
                robust = robust_score, subset
        lists.update(expected_coverage=expected[1], worst_shift_coverage=robust[1])
        for arm, subset in lists.items():
            if len(subset) != BUDGET:
                raise ValueError(f"Underfilled simulation list for {arm}")
            referrals = tuple(POSITIONS[index] for index in subset)
            for condition, shifts in EVALUATION_SHIFTS.items():
                worlds = scenarios(nominal, shifts, eval_jitter)
                counts = [match_count(referrals, world) for world in worlds]
                mean = sum(counts) / len(counts)
                minimum = min(counts)
                grouped[layout, condition, arm].append((mean, minimum))
                rows.append(dict(layout=layout, seed=seed, condition=condition, arm=arm,
                                 referrals_m="|".join(map(str, referrals)), worlds=len(worlds),
                                 mean_matches=mean, worst_matches=minimum))

    summary = [dict(layout=layout, condition=condition, arm=arm, layouts=len(values),
                    mean_matches=sum(x[0] for x in values) / len(values),
                    mean_worst_matches=sum(x[1] for x in values) / len(values))
               for (layout, condition, arm), values in sorted(grouped.items())]
    output.mkdir(parents=True)
    writerows(output / "summary.csv", summary)
    writerows(output / "by_layout.csv", rows)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    protocol = dict(positions_m=POSITIONS, budget=BUDGET, separation_strictly_greater_m=SEPARATION,
                    tolerance_m=TOLERANCE, seeds=SEEDS, layouts_m=LAYOUTS, training_shifts_m=TRAINING_SHIFTS,
                    eval_shifts_m=EVALUATION_SHIFTS, train_worlds_per_shift=5, eval_worlds_per_shift=25,
                    target_reference_jitter_m=4, fit_individual_jitter_m=4, eval_individual_jitter_m=6,
                    exhaustive_feasible_lists=len(subsets), runner_sha256=digest(Path(__file__)),
                    selector_sha256=digest(Path(__file__).with_name("referral_selection.py")),
                    outputs={path.name: digest(path) for path in sorted(output.glob("*.csv"))})
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
