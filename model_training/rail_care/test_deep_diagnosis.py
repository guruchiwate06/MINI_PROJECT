"""Unit tests for Rail-VIVID deep diagnosis spatial, calibration, and peak-selection invariants."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_SCRIPTS = REPO_ROOT / "research" / "rail_vivid_deep_diagnosis" / "scripts"
if str(DIAG_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(DIAG_SCRIPTS))

from diagnosis_common import select_referrals, support_components
from run_phase_dgi_features_labels import robust_per_run_scale
from run_phase_ef_fusion_ranking import logit_safe, per_run_rank, sigmoid
from run_phase_jk_experiment_ladder import build_continuous_scores_ext, peak_filter_table


def _synthetic_run_frame(gaps: bool = False) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    xs1 = np.arange(100.0, 200.0, 2.0)
    xs2 = np.arange(300.0, 400.0, 2.0) if gaps else np.arange(200.0, 300.0, 2.0)
    xs = np.concatenate([xs1, xs2])
    n = len(xs)
    # Two true impulses around x=150 and x=350 (or 250)
    target2 = 350.0 if gaps else 250.0
    probs = 0.05 + 0.85 * np.exp(-0.5 * ((xs - 150.0) / 3.5) ** 2) + 0.75 * np.exp(-0.5 * ((xs - target2) / 3.5) ** 2)
    probs = np.clip(probs, 0.01, 0.99)
    frame = pd.DataFrame(
        dict(
            run_id=["r1"] * n,
            chainage_m=xs,
            support_min_m=xs - 1.0,
            support_max_m=xs + 1.0,
            site_id=[1] * n,
            label=[0] * n,
        )
    )
    sites = pd.DataFrame(dict(id=[1, 2], chainage_m=[150.0, target2]))
    return frame, probs, sites


class DeepDiagnosisInvariantTests(unittest.TestCase):
    def test_support_components_gap_split(self) -> None:
        lo = np.array([0.0, 5.0, 10.0, 50.0, 55.0])
        hi = np.array([5.0, 10.0, 15.0, 55.0, 60.0])
        comp = support_components(lo, hi)
        self.assertEqual(comp.tolist(), [0, 0, 0, 1, 1])

    def test_continuous_subgrid_respects_support_gaps_and_bounds(self) -> None:
        frame, probs, sites = _synthetic_run_frame(gaps=True)
        for kernel in ("box", "cosine", "epanechnikov", "triangle", "gaussian"):
            out = build_continuous_scores_ext(frame, probs, sites, kernel=kernel, radius_m=10.0, step_m=0.5)
            self.assertGreater(len(out), 0)
            self.assertTrue(np.all(np.isfinite(out["probability"])))
            self.assertTrue(((out["probability"] >= 0.0) & (out["probability"] <= 1.0)).all())
            # Ensure ZERO continuous points fall inside the unsupported [200, 300] track gap
            in_gap = (out["chainage_m"] > 201.0) & (out["chainage_m"] < 299.0)
            self.assertFalse(in_gap.any(), f"Interpolated points leaked across gap for kernel={kernel}")

    def test_peak_only_fixes_exact_plateau_shoulder_splitting(self) -> None:
        # Broad smooth plateau around x=150 where two +-12.5m shoulders sum > center
        xs = np.arange(0.0, 300.0, 5.0) + 2.5
        # Peak at 152.5 = 0.90; shoulders at 137.5 & 167.5 (30m apart > 20m) = 0.55 each -> sum=1.10!
        # Distant secondary peak at 252.5 = 0.10
        scores = np.full(len(xs), 0.02)
        for i, x in enumerate(xs):
            scores[i] = max(scores[i], 0.90 * np.exp(-0.5 * ((x - 152.5) / 14.0) ** 2))
            if abs(x - 252.5) < 1.0:
                scores[i] = 0.10
        tbl = pd.DataFrame(
            dict(
                run_id="r1",
                chainage_m=xs,
                probability=scores,
                support_min_m=xs - 2.5,
                support_max_m=xs + 2.5,
            )
        )
        # Unfiltered exact picks shoulders ~137.5 & ~167.5 instead of center 152.5!
        raw_exact = select_referrals(tbl, budget=2, mode="exact", min_spacing_m=20.0)
        raw_picks = raw_exact.loc[raw_exact["probability"] >= 1.0, "chainage_m"].tolist()
        self.assertTrue(all(abs(px - 152.5) > 5.0 for px in raw_picks), "Expected raw exact MILP shoulder split")

        # Peak-filtered exact recovers center 152.5 AND 252.5!
        pk_mask = peak_filter_table(tbl)
        pk_exact = select_referrals(tbl, budget=2, mode="exact", min_spacing_m=20.0, candidate_mask=pk_mask)
        pk_picks = pk_exact.loc[pk_exact["probability"] >= 1.0, "chainage_m"].tolist()
        self.assertIn(152.5, pk_picks)
        self.assertIn(252.5, pk_picks)
        self.assertGreater(abs(pk_picks[0] - pk_picks[1]), 20.0)

    def test_calibration_and_scaling_safety(self) -> None:
        df = pd.DataFrame(
            dict(
                run_id=["a", "a", "a", "b", "b", "b"],
                f1=[1.0, 2.0, 3.0, 100.0, 200.0, 300.0],
                f_const=[5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            )
        )
        scaled = robust_per_run_scale(df, ["f1", "f_const"])
        self.assertTrue(np.all(np.isfinite(scaled.to_numpy())))
        self.assertTrue(np.allclose(scaled["f1"].iloc[:3].to_numpy(), scaled["f1"].iloc[3:].to_numpy()))

        ranks = per_run_rank(df, np.array([10.0, 30.0, 20.0, 0.1, 0.3, 0.2]))
        self.assertTrue(np.allclose(ranks[:3], [1 / 3, 1.0, 2 / 3]))
        self.assertTrue(np.allclose(ranks[3:], [1 / 3, 1.0, 2 / 3]))

        extreme = np.array([0.0, 1e-10, 0.5, 1.0 - 1e-10, 1.0])
        rt = sigmoid(logit_safe(extreme))
        self.assertTrue(np.all(np.isfinite(rt)))
        self.assertAlmostEqual(float(rt[2]), 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
