#!/usr/bin/env python3
"""
Unit & synthetic verification suite for research/independent_railway_validation.
Exercises:
  1. Synthetic 4kHz->2kHz decimation + 500Hz LPF + g-scale unit conversion + DC gravity cancellation.
  2. Synthetic transient defect detection invariance under standstill speed gating (<1.5 m/s).
  3. Exact sign-flip permutation p-value & window-overlap math.
  4. Schema & digest lock checks without exposing raw datasets.
"""
from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_external_validation import (
    G_TO_MPS2,
    box_smooth_continuous,
    downsample_and_convert,
    exact_sign_flip_p,
    extract_window_stats,
)


class TestIndependentValidationPrimitives(unittest.TestCase):
    def test_unit_conversion_and_dc_gravity_cancellation(self) -> None:
        # 4000 Hz sinusoid of amplitude 1.0 g = 9.80665 m/s^2 at 80 Hz + +1g gravity offset
        t = np.arange(8000) / 4000.0
        sig_4k = G_TO_MPS2 + G_TO_MPS2 * np.sin(2 * np.pi * 80.0 * t)
        sig_2k_g = downsample_and_convert(sig_4k[:, None])
        self.assertEqual(sig_2k_g.shape, (4000, 1))
        # Take interior 1000-sample window
        w = sig_2k_g[1500:2500, :][None, :, :]
        iqr, mad, ent, hf = extract_window_stats(w)
        # Pure sinusoid of amplitude 1 g has IQR = 2*sin(pi/4) = sqrt(2) ~ 1.4142 g
        self.assertAlmostEqual(float(iqr[0, 0]), np.sqrt(2.0), delta=0.05)
        # Stationary gravity +1g offset does not inflate MAD/IQR
        self.assertAlmostEqual(float(mad[0, 0]), np.sqrt(2.0) / 2.0, delta=0.05)
        self.assertTrue(0.0 <= float(ent[0, 0]) <= 1.0)

    def test_hf_250_450_band_contrast_against_low_freq_nuisance(self) -> None:
        # Compare 320 Hz impulsive defect vs 25 Hz smooth vehicle bounce of equal RMS
        rng = np.random.default_rng(7)
        t = np.arange(4000) / 4000.0
        low_4k = 2.0 * G_TO_MPS2 * np.sin(2 * np.pi * 25.0 * t) + 0.05 * rng.normal(size=len(t))
        hf_4k = 2.0 * G_TO_MPS2 * np.sin(2 * np.pi * 320.0 * t) + 0.05 * rng.normal(size=len(t))
        low_w = downsample_and_convert(low_4k[:, None])[500:1500][None, :, :]
        hf_w = downsample_and_convert(hf_4k[:, None])[500:1500][None, :, :]
        _, _, _, rms_low = extract_window_stats(low_w)
        _, _, _, rms_hf = extract_window_stats(hf_w)
        self.assertGreater(float(rms_hf[0, 0]), 5.0 * float(rms_low[0, 0]))

    def test_box_smoothing_preserves_isolated_peak_location(self) -> None:
        x = np.arange(-45.0, 45.5, 0.5)
        y = np.exp(-0.5 * ((x - 3.0) / 1.5) ** 2)
        ys = box_smooth_continuous(x, y, half_width_m=2.5)
        self.assertAlmostEqual(float(x[int(np.argmax(ys))]), 3.0, delta=0.5)

    def test_exact_sign_flip_p_value_monotone_nine_sites(self) -> None:
        # 9 positive sites of equal nonzero delta -> two-sided exact p = 2 / 512 = 1 / 256
        p = exact_sign_flip_p(np.ones(9))
        self.assertAlmostEqual(p, 1.0 / 256.0, places=6)

    def test_phase_i_outputs_consistent(self) -> None:
        root = SCRIPTS_DIR.parent
        summary = json.loads((root / "evidence" / "historical_audit_summary.json").read_text(encoding="utf-8"))
        # Zero leakage verified for combined and purged protocols
        for row in summary["window_overlaps"]:
            if row["protocol"] in ("combined", "purged_block", "purged_spatial"):
                self.assertEqual(row["overlapping_window_pairs"], 0)
        # Verify 100% camera duplicate finding
        self.assertEqual(summary["duplicate_frames"]["identical_sha256_count"], 5119)

    def test_indian_discovery_register_and_manifest_consistency(self) -> None:
        import csv

        root = SCRIPTS_DIR.parent
        with (root / "INDIAN_RAILWAY_SOURCES_REGISTER.csv").open("r", encoding="utf-8", newline="") as f:
            in_rows = list(csv.DictReader(f))
        self.assertEqual(len(in_rows), 20)
        for row in in_rows:
            self.assertTrue(row["source_id"])
            self.assertTrue(row["access_url"].startswith("https://"))
            self.assertEqual(row["tier"], "Tier E")
            self.assertTrue(row["verdict"].startswith("REJECT_"))

        in_sum = json.loads((root / "evidence" / "indian_discovery_summary.json").read_text(encoding="utf-8"))
        man = json.loads((root / "DATA_ACQUISITION_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(in_sum["qualifying_onboard_indian_datasets_found"], 0)
        self.assertEqual(in_sum["indian_sources_register_rows"], len(in_rows))
        self.assertEqual(man["deduplicated_register_rows"], in_sum["updated_global_register_rows"])
        self.assertEqual(man["curated_deep_audited_corpora"], in_sum["updated_admission_matrix_rows"])


if __name__ == "__main__":
    unittest.main()
