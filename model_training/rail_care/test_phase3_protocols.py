"""Synthetic tests for Phase III claim gates and label-free analysis."""

from dataclasses import replace
from datetime import date, timedelta
import unittest

import numpy as np

from phase3_maintenance_protocol import HORIZON, Observation, forward_split, outcome
from run_phase3_label_free import date_split, fit_models, rank_agreement


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.first = date(2030, 1, 1)
        self.followup = self.first + timedelta(days=200)
        self.base = Observation(self.first, "synthetic-site", "synthetic-pass", True, self.followup)

    def test_outcome_requires_verified_work_and_complete_followup(self):
        day = self.first + HORIZON
        unverified = replace(self.base, executed_date=day, episode_id="synthetic-episode")
        verified = replace(unverified, execution_verified=True, work_link_verified=True)
        self.assertIsNone(outcome(unverified))
        self.assertEqual(outcome(verified), 1)
        self.assertEqual(outcome(self.base), 0)
        self.assertIsNone(outcome(replace(self.base, followup_through=day - timedelta(days=1))))
        self.assertIsNone(outcome(replace(verified, track_reference_verified=False)))

    def test_forward_split_purges_and_guards_groups(self):
        cutoff = self.first + timedelta(days=90)
        boundary = replace(self.base, as_of=cutoff - HORIZON, acquisition_id="boundary")
        future = replace(self.base, as_of=cutoff)
        with self.assertRaises(ValueError):
            forward_split([self.base, future], cutoff)
        future = replace(future, acquisition_id="future", asset_id="B")
        train, test = forward_split([self.base, boundary, future], cutoff, {"B"})
        self.assertEqual((train, test), ([0], [2]))

    def test_date_groups_and_margin(self):
        days = np.array([self.first + timedelta(days=i) for i in range(50) for _ in range(2)])
        left, right = date_split(days, np.ones(len(days), dtype=bool))
        self.assertEqual(int(right.sum()), 20)
        self.assertEqual(int(left.sum()), 66)
        self.assertGreater(min(days[right]) - max(days[left]), timedelta(days=7))

    def test_all_models_return_shared_finite_test_scores(self):
        x = np.random.default_rng(7).normal(size=(128, 12))
        scorer, _ = fit_models(x[:96])
        scores = scorer(x[96:])
        self.assertEqual(len(scores), 5)
        for values in scores.values():
            self.assertEqual(len(values), 32)
            self.assertTrue(np.isfinite(values).all())
            self.assertAlmostEqual(rank_agreement(values, values)["spearman"], 1.0)
            self.assertEqual(rank_agreement(values, values)["top_decile_soft_overlap"], 1.0)
        self.assertIsNone(rank_agreement(np.ones(20), np.ones(20))["spearman"])


if __name__ == "__main__":
    unittest.main()
