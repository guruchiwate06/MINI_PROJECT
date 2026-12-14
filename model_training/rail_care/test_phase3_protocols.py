"""Synthetic tests for Phase III claim gates and label-free analysis."""

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from phase3_maintenance_protocol import HORIZON, Observation, forward_split, outcome
from run_dr_train_canonical_numeric_qc import read_json, write_json
from run_phase3_beechview_coverage import coverage
from run_phase3_label_free import date_split, fit_models, rank_agreement
from run_phase3_schedule_register import schedule_register
import run_phase3_label_free as benchmark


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

    def test_service_boundaries(self):
        cohort = {("LRV4306", day, "1", "1", 4, 1): {}
                  for day in ("20160326", "20160327", "20160924", "20160925")}
        result = coverage(cohort)
        for row in result["counts"]:
            self.assertEqual([row[key] for key in ("before", "closed", "after_reopening")], [1, 2, 1])

    def test_duplicates_quarantined_across_acquisition_days(self):
        base = {"decoded_hash": "same", "duplicate_signature": None}
        rows = [{"channels": {"mount": base}, "identity": ["LRV4313", "20300101"]},
                {"channels": {"mount": base}, "identity": ["LRV4313", "20300201"]},
                {"channels": {"mount": {**base, "decoded_hash": "other"}},
                 "identity": ["LRV4313", "20300202"]}]
        self.assertEqual(benchmark.exclude_duplicates(rows), {0, 1})

    def test_distinct_schedule_records_keep_source_ordinals(self):
        row = {"Start Date": "04/01/2015", "End Date": "04/01/2015", "Location": "Synthetic crossover",
               "Track or lane being worked on": "Inbound", "Type of Work": "Tamping",
               "Start Time": "01:00 AM", "End Time": "03:00 AM"}
        other = {**row, "Type of Work": "Tentative, tamping"}
        records = schedule_register([row, row, other])
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["source_data_row_ordinals"], [1, 2])
        self.assertEqual(records[1]["additional_blockers"], ["tentative"])
        self.assertTrue(all(not x["eligible_positive"] and not x["eligible_negative"] for x in records))

    def test_synthetic_end_to_end_aggregate(self):
        rng = np.random.default_rng(23)
        rows = []
        start = date(2031, 1, 1)
        for i in range(36):
            for vehicle in ("LRV4306", "LRV4313"):
                for region in (3, 5):
                    for acquisition in ("1", "2"):
                        checksummed = str(len(rows))
                        channels = {}
                        for mount in ("front_cabinet", "rear_cabinet"):
                            entry = {"centered_rms": float(rng.uniform(0.1, 2.0)), **{
                                f"band_{j}": float(rng.uniform(0.01, 0.9)) for j in range(5)}}
                            channels[mount] = {
                                **entry, "decoded_hash": f"{checksummed}-{mount}", "duplicate_signature": None,
                                "variants": {"short_windows": entry, "resampled": entry, "noise": entry},
                            }
                        rows.append({
                            "identity": [vehicle, (start + timedelta(days=2 * i)).strftime("%Y%m%d"),
                                         acquisition, "1", region, 1],
                            "channels": channels,
                            "gps": dict(status="route_supported", layout_direction="inbound",
                                        chainage_start_m=250, chainage_end_m=1000, speed_proxy_m_s=7.5),
                        })
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_json(root / "aggregate.json", dict(mode="full", level1_eligible=len(rows)))
            write_json(root / "features_00000.json", dict(rows=rows))
            output = root / "benchmark.json"
            with patch.object(benchmark, "BOOTSTRAPS", 3):
                benchmark.run(root, output)
            result = read_json(output)
        self.assertEqual(result["common_feature_traversals"], len(rows))
        self.assertEqual(result["cross_vehicle_matched_characterization"]["matched_dates"], 36)
        time_result = result["splits"]["time_LRV4306"]
        self.assertEqual(time_result["status"], "estimated")
        self.assertAlmostEqual(
            time_result["methods"]["isolation_forest"]["variants"]["noise"]["spearman"], 1.0)


if __name__ == "__main__":
    unittest.main()
