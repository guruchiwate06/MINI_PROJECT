"""Exhaustive and adversarial synthetic checks for fixed-referral scoring."""

from itertools import combinations, permutations
from random import Random
import unittest

from referral_selection import (
    FeasibleSubsets, exact_additive, greedy, marginal_coverage, ordered_match, uniform_spatial,
)
from run_referral_optimization import EventScorer, fixed_referrals, pd, score_passes, segment_table, target_positions


def brute_match(referrals, targets, tolerance):
    best = (0, 0.0)
    for size in range(1, min(len(referrals), len(targets)) + 1):
        for chosen in combinations(referrals, size):
            for assigned in permutations(targets, size):
                errors = [abs(a - b) for a, b in zip(chosen, assigned, strict=True)]
                if max(errors) <= tolerance:
                    best = max(best, (size, -sum(errors)))
    return best[0], -best[1]


def route(points, run="pass"):
    return pd.DataFrame(
        [(x, x - 0.5, x + 0.5, float(flag), run) for x, flag in points],
        columns=["chainage_m", "support_min_m", "support_max_m", "probability", "run_id"],
    )


class ReferralSelectionTests(unittest.TestCase):
    def test_exact_and_sampler_equal_exhaustive_search(self):
        rng = Random(5280)
        for _ in range(250):
            positions = sorted(rng.sample(range(40), rng.randrange(1, 9)))
            scores = [rng.randrange(8) for _ in positions]
            budget = rng.randrange(1, 6)
            separation = rng.randrange(10)
            feasible = [
                chosen for n in range(budget + 1) for chosen in combinations(range(len(positions)), n)
                if all(positions[j] - positions[i] > separation for i, j in zip(chosen, chosen[1:]))
            ]
            expected = min(feasible, key=lambda choice: (-len(choice), -sum(scores[i] for i in choice), choice))
            self.assertEqual(exact_additive(positions, scores, budget, separation), expected)
            distribution = FeasibleSubsets(positions, budget, separation)
            expected_sets = {choice for choice in feasible if len(choice) == len(expected)}
            count = distribution.counts[distribution.cardinality][0]
            self.assertEqual({distribution.unrank(i) for i in range(count)}, expected_sets)
            self.assertEqual(list(distribution.draw(10, 14)), list(distribution.draw(10, 14)))

    def test_strict_boundary_and_budget_shortfall(self):
        positions = (0, 20, 40)
        scores = (0.6, 0.9, 0.6)
        self.assertEqual(greedy(positions, scores, 2, 20), (1,))
        self.assertEqual(exact_additive(positions, scores, 2, 20), (0, 2))
        self.assertEqual(exact_additive(positions, scores, 10, 20), (0, 2))
        self.assertEqual(exact_additive((), (), 1, 20), ())

    def test_marking_and_geometry(self):
        positions = (0, 10, 30, 60)
        probabilities = (0.3, 0.9, 0.8, 0.3)
        frame = route(zip(positions, probabilities))
        expected = tuple(i for i, score in enumerate(fixed_referrals(frame, 2).probability) if score)
        self.assertEqual(greedy(positions, probabilities, 2, 20), expected)
        spaced = uniform_spatial((0, 1, 100, 101), (1, 1, 1, 1), 2, 20, 2)
        self.assertEqual(spaced, (0, 2))
        covered = marginal_coverage((0, 10, 30, 40), (1, 1, 1, 4), (0, 0, 1, 1), 2, 20, 15)
        self.assertEqual(covered, (0, 2))

    def test_nonfinite_duplicate_and_irregular_inputs(self):
        for points in ((0, float("nan")), (1, 1), (2, 1)):
            with self.assertRaises(ValueError):
                exact_additive(points, (0.5, 0.8), 2, 20)
        with self.assertRaises(ValueError):
            exact_additive((1, 2), (0.5, float("inf")), 2, 20)
        with self.assertRaises(ValueError):
            ordered_match((1, 1), (1, 2), 20)


class IndependentMetricTests(unittest.TestCase):
    def test_ordered_matching_equals_exhaustive_search(self):
        rng = Random(947)
        for _ in range(450):
            referrals = rng.sample(range(-8, 19), rng.randrange(6))
            targets = rng.sample(range(-8, 19), rng.randrange(6))
            tol = rng.randrange(10)
            self.assertEqual(ordered_match(referrals, targets, tol), brute_match(referrals, targets, tol))

    def test_historical_scorer_edge_cases(self):
        sites = pd.DataFrame({"id": [1, 2, 3, 4], "chainage_m": [-0.5, 5, 10.5, 20]})
        observations = pd.concat([route([(0, 1), (0, 1), (10, 1)]), route([(20, 0)], run="pass2")])
        # Duplicate coordinate anchors merge. The gap target at 5 is outside support,
        # the edge targets are accepted at exactly 0.5m, and pass2 has no active alerts.
        metrics, records = EventScorer(observations, sites, tolerance_m=0.5).score(1, details=True)
        self.assertEqual(metrics["covered_site_traversals"], 3)
        self.assertEqual(metrics["true_positive_events"], 2)
        self.assertEqual(metrics["false_positive_events"], 0)
        self.assertEqual(metrics["false_negative_events"], 1)
        self.assertEqual(target_positions(observations.loc[observations.run_id.eq("pass")], sites), (-0.5, 10.5))
        self.assertEqual(set(records.site_id), {1, 3, 4})
        empty_targets, _ = EventScorer(observations, sites.iloc[:0]).score(1)
        self.assertEqual(empty_targets["true_positive_events"], 0)
        self.assertEqual(empty_targets["false_positive_events"], 2)
        empty_observations, _ = EventScorer(observations.iloc[:0], sites).score(1)
        self.assertIsNone(empty_observations["event_recall"])

    def test_site_labels_do_not_change_aggregated_scores_or_referrals(self):
        raw = route([(2.5, 0.8), (7.5, 0.2), (12.5, 0.6), (17.5, 0.3), (22.5, 0.1)])
        raw["support_min_m"] = raw.chainage_m - 2.5
        raw["support_max_m"] = raw.chainage_m + 2.5
        raw = pd.concat([raw, raw.assign(run_id="pass2", probability=raw.probability * 0.75)])
        targets_a = pd.DataFrame({"id": [1], "chainage_m": [7.5]})
        targets_b = pd.DataFrame({"id": [17], "chainage_m": [22.5]})
        segments_a = segment_table(raw, targets_a, 5, 6, 18)
        segments_b = segment_table(raw, targets_b, 5, 6, 18)
        self.assertFalse(segments_a.label.equals(segments_b.label))
        for mode in ("mean", "local_mean"):
            scored_a = score_passes(segments_a, ["pass", "pass2"], mode)
            scored_b = score_passes(segments_b, ["pass", "pass2"], mode)
            pd.testing.assert_series_equal(scored_a.probability, scored_b.probability)
            pd.testing.assert_series_equal(
                fixed_referrals(scored_a, 2).probability, fixed_referrals(scored_b, 2).probability,
            )
            self.assertEqual(
                exact_additive(tuple(scored_a.chainage_m), tuple(scored_a.probability), 2, 20),
                exact_additive(tuple(scored_b.chainage_m), tuple(scored_b.probability), 2, 20),
            )

    def test_tolerance_and_nested_budget_cardinality(self):
        positions = (1, 4, 6, 14)
        targets = (2, 3, 11)
        hits = [ordered_match(positions[:budget], targets, 3)[0] for budget in range(5)]
        self.assertEqual(hits, sorted(hits))
        hits = [ordered_match(positions, targets, tolerance)[0] for tolerance in range(10)]
        self.assertEqual(hits, sorted(hits))
        self.assertEqual(ordered_match((1, 4), targets, 4), ordered_match((-1, -4), (-2, -3, -11), 4))


if __name__ == "__main__":
    unittest.main()
