"""Unit and synthetic physical tests for the Physics-Calibrated Multi-Scale Consensus (PCMC) pipeline."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "model_training"))

from pcmc.core import ROBUST18_COLS, ROBUST18_COLS_ORDERED, build_continuous_map
from pcmc.multiscale import build_multiscale_peak_table, compute_exact_oracle_headroom
from pcmc.physics import fit_speed_baseline_models
from pcmc.registration import _bp_envelope, estimate_pair_lag_ms, synthetic_timestamp_offset_test
from pcmc.stability import fit_rf18_configurable


class TestPCMC(unittest.TestCase):
    def test_synthetic_timestamp_offset_recovery(self) -> None:
        res = synthetic_timestamp_offset_test(speed_mps=6.25, offset_s=0.25)
        self.assertAlmostEqual(res["atob_zero_err_m"], 0.0, delta=0.8)
        self.assertAlmostEqual(res["btoa_zero_err_m"], 0.0, delta=0.8)
        self.assertAlmostEqual(res["atob_observed_shift_m"], 1.5625, delta=1e-4)
        self.assertAlmostEqual(res["btoa_observed_shift_m"], -1.5625, delta=1e-4)

    def test_multichannel_known_lag_recovery(self) -> None:
        fs = 2000.0
        n = 6000
        t = np.arange(n, dtype=float) / fs
        pulse1 = np.exp(-0.5 * ((t - 1.0) / 0.015) ** 2) * np.sin(2.0 * np.pi * 85.0 * t)
        pulse2 = np.exp(-0.5 * ((t - 1.15) / 0.015) ** 2) * np.sin(2.0 * np.pi * 85.0 * (t - 0.15))
        sig = np.column_stack([pulse1, pulse2]) + 0.01 * np.random.default_rng(7).normal(size=(n, 2))
        env = _bp_envelope(sig, fs_hz=fs, low_hz=20.0, high_hz=450.0)
        lag_ms, corr = estimate_pair_lag_ms(env[:, 0], env[:, 1], fs_hz=fs, max_lag_ms=400.0)
        self.assertGreater(corr, 0.85)
        self.assertAlmostEqual(lag_ms, 150.0, delta=2.5)

    def test_rf_column_order_sensitivity_mechanism(self) -> None:
        rng = np.random.default_rng(123)
        n = 180
        X = rng.normal(size=(n, 18))
        y = ((X[:, 0] + 0.8 * X[:, 6] - 0.5 * X[:, 12]) > 0.2).astype(int)
        df = pd.DataFrame(X, columns=ROBUST18_COLS_ORDERED)
        df["site_distance_m"] = np.where(y == 1, 2.0, 30.0)
        df["label"] = y
        df["eligible_supervised"] = True
        df["site_id"] = np.where(y == 1, 1, 2)

        m_sq_a = fit_rf18_configurable(df, 42, ROBUST18_COLS_ORDERED, max_features="sqrt")
        m_sq_b = fit_rf18_configurable(df, 42, ROBUST18_COLS, max_features="sqrt")
        p_sq_a = m_sq_a.predict_proba(df[ROBUST18_COLS_ORDERED])[:, 1]
        p_sq_b = m_sq_b.predict_proba(df[ROBUST18_COLS])[:, 1]
        diff_sq = float(np.max(np.abs(p_sq_a - p_sq_b)))
        self.assertGreater(diff_sq, 1e-3)

        m_all_a = fit_rf18_configurable(df, 42, ROBUST18_COLS_ORDERED, max_features=1.0)
        m_all_b = fit_rf18_configurable(df, 42, ROBUST18_COLS, max_features=1.0)
        p_all_a = m_all_a.predict_proba(df[ROBUST18_COLS_ORDERED])[:, 1]
        p_all_b = m_all_b.predict_proba(df[ROBUST18_COLS])[:, 1]
        diff_all = float(np.max(np.abs(p_all_a - p_all_b)))
        # Even max_features=1.0 inspects shuffled features on ties/thresholds, so check sqrt variance >> max_features=1.0
        self.assertLess(diff_all, diff_sq)

    def test_multiscale_gap_isolation_and_oracle_tiers(self) -> None:
        # Two disjoint components: [100..220] and [300..420] with sites at 150m & 165m (15m apart -> >20m spacing conflict!)
        xs1 = np.arange(100.0, 220.0, 2.0)
        xs2 = np.arange(300.0, 420.0, 2.0)
        xs = np.r_[xs1, xs2]
        df = pd.DataFrame(
            {
                "run_id": ["AtoB_20_1"] * len(xs),
                "chainage_m": xs,
                "support_min_m": xs - 1.5,
                "support_max_m": xs + 1.5,
                "label": np.zeros(len(xs), dtype=int),
                "site_distance_m": np.full(len(xs), 30.0),
                "target_speed_kmh": np.full(len(xs), 20.0),
                "direction": ["AtoB"] * len(xs),
            }
        )
        scores = np.exp(-0.5 * ((xs - 150.0) / 3.0) ** 2) + 0.9 * np.exp(-0.5 * ((xs - 165.0) / 3.0) ** 2) + 0.6 * np.exp(-0.5 * ((xs - 350.0) / 4.0) ** 2)
        sites = pd.DataFrame({"id": [1, 2], "chainage_m": [150.0, 165.0], "type": ["Joints", "Joints"]})

        cmap = build_continuous_map(df, scores, sites, kernel="box", radius_m=5.0, step_m=0.5)
        in_gap = (cmap["chainage_m"] > 225.0) & (cmap["chainage_m"] < 295.0)
        self.assertEqual(int(in_gap.sum()), 0)

        pks = build_multiscale_peak_table(df, scores, sites, anchor_mode="union_5_10", refine_centroid_m=0.0)
        scaffold = pd.DataFrame(
            [
                {"run_id": "AtoB_20_1", "comp_min_m": 98.5, "comp_max_m": 221.5},
                {"run_id": "AtoB_20_1", "comp_min_m": 298.5, "comp_max_m": 421.5},
            ]
        )
        # Sites at 150m & 165m are <=20m apart -> availability=2, feasible under >20m spacing=1!
        ora = compute_exact_oracle_headroom(pks, sites, scaffold, budget=3, tolerance_m=5.0, min_spacing_m=20.0)
        self.assertEqual(ora["opportunities"], 2)
        self.assertEqual(ora["candidate_availability_hits"], 2)
        self.assertEqual(ora["feasible_budget_hits"], 1)

    def test_zero_leakage_speed_fit_ignores_positives(self) -> None:
        df = pd.DataFrame(
            {
                "eligible_supervised": [True] * 8,
                "label": [0, 0, 0, 0, 0, 0, 1, 1],
                "target_speed_kmh": [20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 20.0, 30.0],
                "phys_mad_no2": [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 100.0, 100.0],
            }
        )
        m = fit_speed_baseline_models(df, ["phys_mad_no2"])
        slope, inter = m["phys_mad_no2"]
        self.assertAlmostEqual(slope, 0.1, delta=1e-6)
        self.assertAlmostEqual(inter, -1.0, delta=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
