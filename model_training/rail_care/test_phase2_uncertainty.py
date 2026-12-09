"""Cross-check the synthetic simulator's cardinality-only matcher."""

import random
import unittest

from referral_selection import ordered_match
from run_phase2_uncertainty import TOLERANCE, match_count


class SyntheticMatchingTest(unittest.TestCase):
    def test_ordered_match_between_boundaries_and_duplicate_targets(self):
        self.assertEqual(match_count((10, 40), (2, 18, 48)), 2)
        self.assertEqual(match_count((10, 40), (1, 19, 49)), 0)
        self.assertEqual(match_count((10, 15), (12, 12)), 2)

    def test_cardinality_agrees_with_independent_dynamic_program(self):
        rng = random.Random(44)
        for _ in range(500):
            referrals = sorted(rng.sample(range(100), rng.randrange(8)))
            targets = sorted(rng.choices(range(100), k=rng.randrange(8)))
            self.assertEqual(match_count(referrals, targets),
                             ordered_match(referrals, targets, TOLERANCE)[0])


if __name__ == "__main__":
    unittest.main()
