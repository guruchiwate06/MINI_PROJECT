"""Synthetic safety and learning controls for the temporal repair."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch

from run_v2_temporal_repair import checked_wave, freeze_choice
from v2_temporal_repair import checkpoint_state, fit, model_for, probability, training_labels


class TemporalRepairControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_positive_weight_and_prevalence_use_eligible_training_only(self):
        frame = pd.DataFrame(dict(partition="train", label=[1, 0, 0, 0, -1, 1],
                                  eligible_supervised=[True, True, True, True, False, False]))
        keep, labels, pos, neg = training_labels(frame)
        np.testing.assert_array_equal(keep, [0, 1, 2, 3])
        self.assertEqual((pos, neg), (1, 3))
        self.assertGreater(float(probability(np.array([0.]), "bce", pos, neg)[0]),
                           float(probability(np.array([0.]), "weighted", pos, neg)[0]))
        with self.assertRaisesRegex(ValueError, "outer-train"):
            training_labels(frame.assign(partition="test"))

    def test_selection_reads_only_raw_temporal_arms(self):
        window = pd.DataFrame([
            dict(arm=f"temporal_{name}_{method}", roc_auc=auc, average_precision=.5)
            for name, auc in (("narrow_weighted_e8", .7), ("compact_bce_e8", .5))
            for method in ("mean", "local_mean")
            for _ in range(9)
        ])
        summary = pd.DataFrame([
            dict(arm=arm, selector=selector, grid_m=5, origin_m=0, budget=3, tolerance_m=5,
                 hits=hits, lists=27, referrals=81)
            for arm, hits in (("rf18_moving_average", 20),
                              ("blend25_18_narrow_weighted_e8_moving_average", 23),
                              ("blend25_18_narrow_weighted_e8_local_then_smooth", 21))
            for selector in ("greedy", "exact")
        ])
        result = freeze_choice(summary, window)
        self.assertEqual(result["temporal"], "narrow_weighted_e8")
        self.assertEqual(result["spatial"], "moving_average")
        self.assertEqual(result["greedy_gain_over_matched_rf"], 3)

    def test_window_alignment_keeps_sample_and_channel_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            folder = path / "runs" / "pass"
            folder.mkdir(parents=True)
            data = np.arange(30, dtype=np.float32).reshape(10, 3)
            np.save(folder / "acceleration.npy", data)
            frame = pd.DataFrame(dict(window_id=["a", "b"], run_id="pass",
                                      start_idx=[0, 3], end_idx=[3, 6]))
            obs = checked_wave(path, frame, [3, 1])
            np.testing.assert_array_equal(obs[1], data[3:6, [2, 0]].T)
            with self.assertRaisesRegex(ValueError, "sorted IDs"):
                checked_wave(path, frame.iloc[::-1], [3, 1])

    def test_skip_and_long_controls_preserve_parameter_count(self):
        wave = torch.randn(3, 6, 128)
        models = [model_for(arch, 6) for arch in ("compact", "compact_skip", "compact_long", "narrow",
                                                 "historical")]
        counts = []
        for model in models:
            counts.append(sum(p.numel() for p in model.parameters()))
            output = model(wave)
            self.assertEqual(tuple(output.shape), (3,))
            output.square().sum().backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))
        self.assertEqual(counts[:3], [1241] * 3)
        self.assertLess(counts[3], counts[4])

    def test_deterministic_pool_matches_historical_forward_and_backward(self):
        custom = model_for("historical", 6)[0].net[-1]
        legacy = torch.nn.AdaptiveAvgPool1d(16)
        for length in (16, 32, 250):
            a = torch.randn(2, 8, length, requires_grad=True)
            b = a.detach().clone().requires_grad_()
            out_a, out_b = custom(a), legacy(b)
            torch.testing.assert_close(out_a, out_b)
            grad = torch.randn_like(out_a)
            out_a.backward(grad)
            out_b.backward(grad)
            torch.testing.assert_close(a.grad, b.grad)

    @unittest.skipUnless(torch.cuda.is_available(), "CPU-only environment")
    def test_cuda_logits_match_cpu_for_identical_waveforms(self):
        import copy

        waves = torch.linspace(-2, 2, 6000).reshape(1, 6, 1000)
        for arch in ("compact", "compact_skip", "compact_long", "narrow", "historical"):
            with self.subTest(architecture=arch):
                torch.manual_seed(42)
                cpu = model_for(arch, 6).eval()
                gpu = copy.deepcopy(cpu).cuda().eval()
                with torch.backends.cudnn.flags(allow_tf32=False), torch.inference_mode():
                    torch.testing.assert_close(cpu(waves), gpu(waves.cuda()).cpu(), atol=3e-5, rtol=3e-4)

    def test_weighted_fit_loads_only_compatible_checkpoints(self):
        labels = np.array([0] * 12 + [1] * 4)
        frame = pd.DataFrame(dict(partition="train", label=labels, eligible_supervised=True))
        wave = np.random.default_rng(42).standard_normal((16, 6, 64)).astype(np.float32)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fit.pt"
            args = (frame, wave, wave, labels, "compact", "weighted", (1,), 42, "cpu", path)
            original, curve, resources = fit(*args, {"fold": 1})
            repeated, _, _ = fit(*args, {"fold": 1})
            np.testing.assert_array_equal(original[1], repeated[1])
            self.assertEqual(resources["positive_weight"], 3)
            self.assertGreater(curve[0]["median_step_norm"], 0)
            with self.assertRaisesRegex(ValueError, "lineage"):
                checkpoint_state(path, {"fold": 2}, device="cpu")


if __name__ == "__main__":
    unittest.main()
