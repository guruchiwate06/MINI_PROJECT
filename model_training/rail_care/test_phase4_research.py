import hashlib
from io import BytesIO
import json
import unittest

import numpy as np
from scipy.io import savemat

from phase4_admission import CandidateEvidence, classify
from run_phase4_duplicate_leakage import acquisition_components, partition_simulation
from run_phase4_duplicate_verify import compare_arrays, decoded
from run_phase4_external import METHODS, evaluate, freeze_scores
from run_phase4_recorded_dates import matlab_datetime


class DuplicateVerificationTests(unittest.TestCase):
    def test_repacked_native_mat_matches_with_distinct_bytes(self):
        first, second = BytesIO(), BytesIO()
        samples = np.array([[2**53, 2**53 + 1]], dtype=np.int64)
        savemat(first, {"save_var": samples})
        savemat(second, {"save_var": samples}, do_compression=True)
        self.assertNotEqual(first.getvalue(), second.getvalue())
        observed = decoded(first.getvalue(), "save_var")
        self.assertTrue(compare_arrays(observed, decoded(second.getvalue(), "save_var"))["same_decoded_array"])
        self.assertFalse(compare_arrays(observed, samples.astype(float))["same_decoded_array"])
        self.assertFalse(compare_arrays(observed, samples.T)["same_decoded_array"])
        different = samples.copy()
        different[0, 1] -= 1
        self.assertFalse(compare_arrays(observed, different)["same_decoded_array"])

    def test_native_byte_order_and_gps_serial(self):
        first = np.array([1, 3], dtype="<i4")
        second = np.array([1, 3], dtype=">i4")
        self.assertTrue(compare_arrays(first, second)["same_decoded_array"])
        self.assertFalse(compare_arrays(first, second)["same_byte_order"])
        self.assertEqual(matlab_datetime(719529.5).isoformat(), "1970-01-01T12:00:00+00:00")

    def test_transitive_components_bind_acquisition_and_pairs(self):
        keys = [("v", f"2014050{i}", 1, 2, "p") for i in range(1, 6)]
        extra = (*keys[0][:4], "q")
        pairs = [(extra, keys[1]), (keys[1], keys[2])]
        keys.append(extra)
        groups = acquisition_components(keys, pairs)
        self.assertEqual(len({groups[k] for k in (*keys[:3], extra)}), 1)
        self.assertNotEqual(groups[keys[2]], groups[keys[3]])
        outcome = partition_simulation(keys, pairs, 40)
        self.assertGreater(outcome["random_traversal"]["cross_partition_pairs_mean"], 0)
        self.assertEqual(outcome["acquisition_and_decoded_component"]["cross_partition_pairs_mean"], 0)
        self.assertEqual(outcome["exclude_implicated"]["duplicate_pairs_in_population"], 0)


class AdmissionTests(unittest.TestCase):
    def test_schedule_and_incomplete_negative_do_not_become_labels(self):
        self.assertEqual(classify(CandidateEvidence("schedule")), "SCHEDULE_ONLY")
        supported = dict(within_measured_support=True, location_verified=True, time_and_horizon_verified=True)
        self.assertEqual(classify(CandidateEvidence("negative_window", **supported)), "FOLLOWUP_UNVERIFIED")
        self.assertEqual(classify(CandidateEvidence("reported_work", **supported)), "EXECUTION_UNVERIFIED")
        self.assertEqual(classify(CandidateEvidence("reported_work", **supported, execution_verified=True,
                                                   followup_complete=True)), "VERIFIED_POSITIVE")
        self.assertEqual(classify(CandidateEvidence("negative_window", **supported, no_qualifying_event=True,
                                                   followup_complete=True)), "VERIFIED_NEGATIVE")


def sealed_inputs():
    survey = json.dumps({"targets": [
        {"corridor_id": "A", "block_id": "1", "site_id": "s1", "chainage_m": 10},
        {"corridor_id": "A", "block_id": "1", "site_id": "s2", "chainage_m": 35},
        {"corridor_id": "A", "block_id": "1", "site_id": "s3", "chainage_m": 63},
    ]}).encode()
    positions = {5: 9, 25: 10, 30: 8, 60: 7, 95: 6}
    candidates = [
        {"chainage_m": p, "scores": {m: positions.get(p) if m == "local_rf_tcn" else None for m in METHODS}}
        for p in range(5, 100, 5)]
    manifest = {
        "evidence_type": "synthetic_fixture",
        "survey_sha256": hashlib.sha256(survey).hexdigest(),
        "scoring_fingerprints": {m: "fixture" for m in METHODS},
        "blocks": [{"corridor_id": "A", "pass_id": "P1", "block_id": "1", "span_m": [0, 100],
                    "grid_origin_m": 0, "common_support_m": [[0, 100]], "surveyed_intervals_m": [[0, 100]],
                    "candidates": candidates}],
    }
    return manifest, survey


class BenchmarkTests(unittest.TestCase):
    def test_budget_spacing_matching_and_abstentions(self):
        manifest, survey = sealed_inputs()
        plan = freeze_scores(manifest)
        self.assertEqual(plan["frozen_blocks"][0]["referrals"]["local_rf_tcn"], [25, 60, 95])
        result = evaluate(plan, survey)
        self.assertEqual(result["corridors"]["A"]["local_rf_tcn"]["common_matches"], 1)
        self.assertEqual(result["corridors"]["A"]["moving_average"]["unused_slots"], 3)
        self.assertEqual(result["equal_corridor_mean_difference"], 1 / 3)
        scores = manifest["blocks"][0]["candidates"]
        scores[4]["scores"]["local_rf_tcn"] = 1
        revised = freeze_scores(manifest)
        matched = evaluate(revised, survey)["corridors"]["A"]["local_rf_tcn"]
        self.assertEqual(revised["frozen_blocks"][0]["referrals"]["local_rf_tcn"], [5, 30, 60])
        self.assertEqual(matched["common_matches"], 3)
        self.assertEqual(matched["target_total_localization_error_m"], 13)

    def test_survey_and_plan_mutations_fail_closed(self):
        manifest, survey = sealed_inputs()
        plan = freeze_scores(manifest)
        with self.assertRaisesRegex(ValueError, "preregistered digest"):
            evaluate(plan, survey + b"\n")
        plan["frozen_blocks"][0]["referrals"]["local_rf_tcn"].append(22)
        with self.assertRaisesRegex(ValueError, "plan or scorer changed"):
            evaluate(plan, survey)

    def test_candidate_edge_requires_full_survey_and_field_evidence_requires_custody(self):
        manifest, _ = sealed_inputs()
        last = manifest["blocks"][0]["candidates"].pop()
        with self.assertRaisesRegex(ValueError, "Every eligible grid cell"):
            freeze_scores(manifest)
        manifest["blocks"][0]["candidates"].append(last)
        manifest["blocks"][0]["candidates"][0]["chainage_m"] = 0
        with self.assertRaisesRegex(ValueError, "lacks common surveyed support"):
            freeze_scores(manifest)
        manifest["evidence_type"] = "independent_survey"
        with self.assertRaisesRegex(ValueError, "needs a named admission"):
            freeze_scores(manifest)


if __name__ == "__main__":
    unittest.main()
